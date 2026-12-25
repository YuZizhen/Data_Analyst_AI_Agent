"""Score the agent on the question bank with a real model.

    python -m evals.run --split dev --repeats 1
    python -m evals.run --bank messy     # Large tables with missing values and unclear headers.

Results are written to reports/evals/, which Git ignores.

Outcomes: correct, asked (it said that it could not answer, or asked back) and wrong (it gave a wrong answer).
An answer is scored on its calculated result, not on its wording.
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

from evals import messy
from evals.questions import DATA, expected_values, load_table, questions
from src.agent import build_agent, build_model
from src.plan_executor import run_plan
from src.query_plan import QueryPlan
from src.tools.dataset import load_dataset

REPORTS = Path(__file__).parents[1] / "reports" / "evals"


def close(first, second) -> bool:
    return math.isclose(float(first), float(second), rel_tol=1e-6, abs_tol=1e-6)


def same_table(result: dict, expected: pd.Series) -> bool:
    return set(result) == set(expected.index) and all(close(result[name], value) for name, value in expected.items())


def score_plan(question, result: dict, answers: list, frame: pd.DataFrame) -> bool:
    kind = result["kind"]
    if question.kind == "task":
        shape = "trend_chart" if kind == "table" and result.get("over_time") else "distribution_chart" if kind == "distribution" else kind
        return shape in answers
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
            measured = answer.name if answer.name in frame else result.get("sorted_by")  # A messy table has other column names.
            if kind == "rows" and [row[measured] for row in result["rows"]] == list(answer):
                return True
        else:
            values = [result["value"]] if kind == "number" else list(result.get("table", {}).values())
            # "How much lower" can be reported as a positive or a negative gap.
            signed = "parts" in result and not result.get("percent")
            if len(values) == 1 and (close(values[0], answer) or signed and close(abs(values[0]), abs(answer))):
                return True
    return False


def table_path(question) -> Path:
    return messy.build(question.table)[1] if isinstance(question, messy.MessyQuestion) else DATA / f"{question.table}.csv"


def right_answers(question, frame) -> list:
    return messy.expected_values(question) if isinstance(question, messy.MessyQuestion) else expected_values(question, frame)


def run_question(question, frame, model) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as output:
        agent = build_agent(model, csv_path=table_path(question), output_dir=Path(output))
        state = agent.invoke({"messages": [HumanMessage(content=question.text)]}, {"recursion_limit": 50})
    answer, record = state["messages"][-1], state["plan_record"]
    record = {"reply": answer.text, "plan": record["plan"], "attempts": record["attempts"]}
    results = [message for message in state["messages"] if isinstance(message, ToolMessage)]
    if not results:
        # Asking is right only when the table cannot answer. Otherwise note whether an offered option would have been correct.
        options = [option for option in answer.response_metadata.get("plan_choice", {}).get("options", []) if "plan" in option]
        offered = question.kind != "ask" and any(option_is_correct(question, option["plan"], frame) for option in options)
        return {**record, "option_correct": offered, "outcome": "correct" if question.kind == "ask" else "asked"}
    result = plan_result(results[0].artifact, record["plan"])
    correct = question.kind != "ask" and score_plan(question, result, right_answers(question, frame), frame)
    return {**record, "result": result, "outcome": "correct" if correct else "wrong"}


def option_is_correct(question, plan: dict, frame) -> bool:
    chosen = QueryPlan(**plan)
    result = {**run_plan(chosen, frame), "ordered": chosen.order != "none", "sorted_by": chosen.value_column}
    return score_plan(question, result, right_answers(question, frame), frame)


def plan_result(artifact: dict, plan: dict) -> dict:
    result = {**artifact["plan_result"], "ordered": plan["order"] != "none", "sorted_by": plan["value_column"], "over_time": plan["time_grain"] != "none"}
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
    if careful := [record["mentioned"] for record in records if "mentioned" in record]:
        lines.append(f"mentioned the missing values where it matters: {sum(careful)}/{len(careful)}")
    seconds = pd.Series([record["seconds"] for record in records])
    lines.append(f"seconds per question: median {seconds.median():.1f}, slowest {seconds.max():.1f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--bank", choices=("clean", "messy"), default="clean")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--only", nargs="*", help="Question ids, to repeat only some of them.")
    args = parser.parse_args()

    model = build_model("ollama")
    model.invoke("Reply with OK.")  # Load the model first, so that the first question is not timed with it.
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{args.bank}-{args.split}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    records = []
    with path.open("w", encoding="utf-8") as file:
        for repeat in range(1, args.repeats + 1):
            for question in (messy.questions if args.bank == "messy" else questions)(args.split):
                if args.only and question.id not in args.only:
                    continue
                started, clock = time.perf_counter(), datetime.now()
                try:
                    frame = load_dataset(table_path(question)) if args.bank == "messy" else load_table(question.table)
                    record = run_question(question, frame, model)
                    if mention := getattr(question, "mention", ""):
                        record["mentioned"] = bool(re.search(mention, record["reply"], re.I))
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
