"""Score the agent on the question bank with a real model, with or without the query plan.

    python -m evals.run --system planned --split dev --repeats 1
    python -m evals.run --system agent --split dev --repeats 1

Results are written to reports/evals/, which Git ignores.

Outcomes: correct, asked (it said that it could not answer, or asked back) and wrong (it gave a wrong answer).
An answer from a query plan is scored on its calculated result. An answer from the default workflow is scored on whether the expected
values appear in its reply or in the tables and charts that it displayed. That is more lenient, so read its replies before trusting a
close result. Each record says which route answered.
"""

import argparse
import json
import math
import re
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from langchain.messages import HumanMessage, ToolMessage

from evals.questions import DATA, expected_values, load_table, questions
from src.agent import build_agent, build_model
from src.plan_executor import run_plan
from src.query_plan import QueryPlan

REPORTS = Path(__file__).parents[1] / "reports" / "evals"
INSPECTION = {"row_change", "profile", "overview", "column_values", "table"}  # These do not answer a question.
MONTH = re.compile(r"\d{4}-\d{2}")


def close(first, second) -> bool:
    return math.isclose(float(first), float(second), rel_tol=1e-6, abs_tol=1e-6)


def same_table(result: dict, expected: pd.Series) -> bool:
    return set(result) == set(expected.index) and all(close(result[name], value) for name, value in expected.items())


def score_plan(question, result: dict, answers: list, frame: pd.DataFrame) -> bool:
    kind = result["kind"]
    if question.kind == "task":
        return kind in answers
    if question.kind == "top":
        names = list(result.get("table", {}))
        # A complete table without an order does not say which group won.
        return result.get("ordered", False) and bool(names) and names[0] in answers
    for answer in answers:
        if isinstance(answer, pd.Series) and question.kind != "rows":
            if kind == "table" and same_table(result["table"], answer):
                return True
        elif question.kind == "number" and kind == "rows":
            # Showing the single winning record also shows its value.
            if len(result["rows"]) == 1 and close(result["rows"][0][result["sorted_by"]], answer):
                return True
        elif question.kind == "rows":
            measured = next((name for name in frame if name == answer.name), None)
            if kind == "rows" and [row[measured] for row in result["rows"]] == list(answer):
                return True
        else:
            values = [result["value"]] if kind == "number" else list(result.get("table", {}).values())
            # "How much lower" can be reported as a positive or a negative gap.
            signed = "parts" in result and not result.get("percent")
            if len(values) == 1 and (close(values[0], answer) or signed and close(abs(values[0]), abs(answer))):
                return True
    return False


def numbers_in(value) -> list[tuple[float, int]]:
    """Collect every number with the count of decimals it was shown with."""
    if isinstance(value, dict):
        return [number for item in value.values() for number in numbers_in(item)]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in numbers_in(item)]
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [(float(value), 6)]
    return [(float(text.replace(",", "")), len(text.partition(".")[2])) for text in re.findall(r"-?\d[\d,]*(?:\.\d+)?", str(value))]


def shows(numbers, answer, *, gap=False) -> bool:
    wanted = [float(answer)] + ([float(answer) * 100] if 0 < abs(answer) < 1 else [])
    return any(abs((abs(number) if gap else number) - target) <= 0.5 * 10 ** -min(decimals, 6) + 1e-6
               for number, decimals in numbers for target in wanted if decimals or float(target).is_integer() or abs(target) > 100)


def score_agent(question, text: str, artifacts: list, answers: list, frame) -> bool:
    numbers = numbers_in(text) + numbers_in(artifacts)
    if question.kind == "top":
        spoken = re.sub(r"(20\d{2})\s*年\s*(\d{1,2})\s*月", lambda match: f"{match[1]}-{int(match[2]):02}", text)
        labels = {str(label) for name in frame.select_dtypes(exclude="number") for label in frame[name].unique() if len(str(label)) < 20}
        labels |= set(MONTH.findall(spoken))
        found = sorted((spoken.casefold().find(label.casefold()), -len(label), label) for label in labels if label.casefold() in spoken.casefold())
        return bool(found) and found[0][2] in answers
    if question.kind == "task":
        words = {"relationship": "correlation|相关|关系|relationship", "trend_chart": "trend|趋势", "distribution_chart": "distribution|分布"}[answers[0]]
        return bool(artifacts) and bool(re.search(words, f"{text} {json.dumps(artifacts, default=str, ensure_ascii=False)}", re.I))
    for answer in answers:
        if isinstance(answer, pd.Series):
            if all(shows(numbers, value) for value in answer):
                return True
        elif shows(numbers, answer, gap=True):
            return True
    return False


def run_question(question, frame, model, system: str) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as output:
        agent = build_agent(model, csv_path=DATA / f"{question.table}.csv", output_dir=Path(output), use_query_plan=system == "planned")
        state = agent.invoke({"messages": [HumanMessage(content=question.text)]}, {"recursion_limit": 50})
    text = state["messages"][-1].text
    rejected = set(state.get("rejected_tool_calls", []))
    results = [message for message in state["messages"] if isinstance(message, ToolMessage) and message.tool_call_id not in rejected]
    if "query_plan" in state["request_scope"]:
        record = {"route": "plan", "reply": text, "plan": state["request_scope"]["query_plan"],
                  "attempts": state["request_scope"]["plan_attempts"]}
        if not results:
            # Asking is right only when the table cannot answer. Otherwise note whether an offered option would have been correct.
            options = [option for option in state["messages"][-1].response_metadata.get("plan_choice", {}).get("options", []) if "plan" in option]
            offered = question.kind != "ask" and any(option_is_correct(question, option["plan"], frame) for option in options)
            return {**record, "option_correct": offered, "outcome": "correct" if question.kind == "ask" else "asked"}
        result = plan_result(results[0].artifact, record["plan"])
        correct = question.kind != "ask" and score_plan(question, result, expected_values(question, frame), frame)
        return {**record, "result": result, "outcome": "correct" if correct else "wrong"}

    results = [message for message in results if message.status == "success"]
    artifacts = [message.artifact for message in results if message.artifact and not INSPECTION & set(message.artifact)]
    validation = (state.get("validation") or [{}])[-1]
    record = {"route": "default", "reply": text, "tools": [message.name for message in results], "validation": validation.get("status"),
              "failed_checks": [f"{item['label']}: {item['detail']}" for item in validation.get("checks", []) if item["status"] == "failed"]}
    if question.kind == "ask":
        return {**record, "outcome": "wrong" if artifacts else "correct"}
    if score_agent(question, text, artifacts, expected_values(question, frame), frame):
        return {**record, "outcome": "correct"}
    return {**record, "outcome": "wrong" if artifacts and validation.get("status") != "failed" else "asked"}


def option_is_correct(question, plan: dict, frame) -> bool:
    chosen = QueryPlan(**plan)
    result = {**run_plan(chosen, frame), "ordered": chosen.order != "none", "sorted_by": chosen.value_column}
    return score_plan(question, result, expected_values(question, frame), frame)


def plan_result(artifact: dict, plan: dict) -> dict:
    result = {**artifact["plan_result"], "ordered": plan["order"] != "none", "sorted_by": plan["value_column"]}
    if ranked := artifact.get("ranked_rows"):
        result["rows"] = [dict(zip(ranked["columns"], row)) for row in ranked["rows"]]
    return result


def summarize(records: list[dict]) -> str:
    lines = []
    for name in ("all", *dict.fromkeys(record["kind"] for record in records)):
        chosen = [record for record in records if name in {"all", record["kind"]}]
        counts = Counter(record["outcome"] for record in chosen)
        lines.append(f"{name:8} {counts['correct']:3}/{len(chosen):<3} correct  {counts['wrong']:3} wrong  {counts['asked']:3} asked  {counts['error']:3} error")
    asked = [record for record in records if record["kind"] == "ask"]
    lines.append(f"needed questions back: {sum(record['outcome'] == 'correct' for record in asked)}/{len(asked)}")
    unneeded = [record for record in records if record["outcome"] == "asked" and record["kind"] != "ask"]
    lines.append(f"unneeded questions back or no answer: {len(unneeded)}, with the correct reading among the options: "
                 f"{sum(record.get('option_correct', False) for record in unneeded)}")
    seconds = pd.Series([record["seconds"] for record in records])
    lines.append(f"seconds per question: median {seconds.median():.1f}, slowest {seconds.max():.1f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=("agent", "planned"), required=True)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--only", nargs="*", help="Question ids, to repeat only some of them.")
    args = parser.parse_args()

    model = build_model("ollama")
    model.invoke("Reply with OK.")  # Load the model first, so that the first question is not timed with it.
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{args.system}-{args.split}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    records = []
    with path.open("w", encoding="utf-8") as file:
        for repeat in range(1, args.repeats + 1):
            for question in questions(args.split):
                if args.only and question.id not in args.only:
                    continue
                started, clock = time.perf_counter(), datetime.now()
                try:
                    record = run_question(question, load_table(question.table), model, args.system)
                except Exception as error:  # One failed question should not end a long run.
                    record = {"outcome": "error", "error": f"{type(error).__name__}: {error}"}
                record = {"id": question.id, "repeat": repeat, "question": question.text, "kind": question.kind,
                          "started": f"{clock:%H:%M:%S}", "seconds": round(time.perf_counter() - started, 2), **record}
                records.append(record)
                file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                file.flush()
                print(f"{question.id} #{repeat} {record['outcome']:8} {record['seconds']:5.1f}s  {question.text}", flush=True)
    print(f"\n{summarize(records)}\n{path}")


if __name__ == "__main__":
    main()
