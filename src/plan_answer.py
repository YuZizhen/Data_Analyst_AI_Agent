"""Answer one question from a query plan, or leave it to the default workflow."""

import re
from uuid import uuid4

import pandas as pd
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException

from src.plan_executor import describe_filters, describe_plan, describe_result, is_chinese, run_plan
from src.query_plan import STATED_METHODS, QueryPlan, date_values, is_number_column, make_plan, plan_prompt, squeeze
from src.request_scope import MAX_SCHEMA_FIELDS, TEXT_ONLY
from src.tools.dataset import PreparedDataset
from src.tools.preprocessing import filter_frame

PLAN_TOOL = "run_query_plan"
DEFINITION = re.compile(r"^(?:什么是|什么叫|解释一下|怎么理解)|是什么(?:意思)?[?？。]?$|是啥[?？]?$|怎么算[?？]?$|\bwhat does .+ mean\b|\bdefinition of\b", re.I)
KNOWLEDGE_PROMPT = """Answer the user's general question from your own knowledge, briefly and in the user's language.
You have not seen the user's table. Do not state or guess any figure from it. Say so when you are not sure."""
NEW_QUESTION = re.compile(r"[?？]|多少|哪|几|什么|吗|怎么|谁|\b(?:how|what|which|who|when|show|list)\b", re.I)
NO_ROWS = "No rows match these conditions."
MAX_OPTIONS = 4
RECORD_ID = re.compile(r"(?:^|_)id$|编号|序号", re.I)
MAX_PROMPT_LENGTH = 12_000  # Leaves room for the plan in the default Ollama context of 8192 tokens.
CHART_WORDS = re.compile(r"图|趋势|走势|分布|\b(?:plot|chart|graph|draw|histogram|scatter|trends?|distribution)\b", re.I)
TABLE_WORK = re.compile(
    r"缺失|空值|去重|重复|清洗|清理|转换|转成|恢复|保存|另存|预览|字段|列名|类型|沿用|当前范围"
    r"|\b(?:missing|duplicates?|clean|convert|reset|save|preview|columns?|schema)\b", re.I,
)
FOLLOW_UP = re.compile(
    r"^(?:那|再|还有|换成|改成|确认)|呢[?？]?$|刚才|上面|上一|上轮|之前|这些|那些|这批|其中|它|继续|同样"
    r"|\b(?:those|these|that|them|it|previous|above|same|instead|again)\b|^(?:and|what about|how about|only|now)\b", re.I,
)


def suits_query_plan(messages, frame: pd.DataFrame) -> bool:
    """Keep charts, table preparation and follow-up questions in the default workflow."""
    question = messages[-1].text.strip()
    earlier = messages[:-1]
    if any(isinstance(message, HumanMessage) for message in earlier) and FOLLOW_UP.search(question):
        return False
    if earlier and earlier[-1].response_metadata.get("scope_choice"):
        return False
    if CHART_WORDS.search(TEXT_ONLY.sub("", question)) or TABLE_WORK.search(question):
        return False
    if sum(bool(pattern.search(question)) for pattern in STATED_METHODS.values()) > 1:
        return False
    return len(frame.columns) <= MAX_SCHEMA_FIELDS


def filter_steps(plan: QueryPlan, frame: pd.DataFrame) -> list[dict] | None:
    """Express the plan's filters as filter_rows steps, so that a follow-up question can build on them."""
    steps = []
    for item in plan.filters:
        if date_values(frame[item.column]) is not None:
            return None
        values = item.values if item.operator != "in" else [item.values]
        operator = "not_equals" if item.operator == "not_in" else item.operator
        steps += [{"column_name": item.column, "operator": operator, "value": value} for value in values]
    return steps


def apply_steps(prepared: PreparedDataset | None, frame: pd.DataFrame, steps: list[dict]) -> PreparedDataset:
    records = list(prepared.steps) if prepared else []
    for step in steps:
        before = len(frame)
        frame = filter_frame(frame, **step)
        records.append({"tool": "filter_rows", "parameters": step, "rows_before": before, "rows_after": len(frame),
                        "detail": f"Applied filter {step['column_name']} {step['operator']} {step['value']!r}."})
    return PreparedDataset(frame, tuple(records))


def display_artifact(plan: QueryPlan, result: dict, working_rows: int) -> dict:
    """Reuse the artifact formats of the existing tools, so that tables and the execution record show the result."""
    artifact = {"plan_result": {key: value for key, value in result.items() if key != "rows"}}
    if result["kind"] == "rows":
        columns = list(dict.fromkeys(name for row in result["rows"] for name in row))
        rows = [[None if pd.isna(row[name]) else row[name] for name in columns] for row in result["rows"]]
        artifact["ranked_rows"] = {"columns": columns, "rows": rows, "working_rows": working_rows, "rows_with_sort_value": result["used"]}
    elif result["kind"] == "table":
        scale = 100 if result["percent"] else 1
        artifact["group_summary"] = {
            "groups": [{"group": name, "value": value * scale, "valid_rows": int(result["rows_per_group"][name])}
                       for name, value in result["table"].items()],
            "group_count": result["groups"], "rows_used": int(sum(result["rows_per_group"].values())), "working_rows": working_rows,
        }
    elif plan.compute == "none" and plan.method == "count":
        artifact["row_count"] = {"rows": result["used"]}
    return artifact


def make_state(plan: QueryPlan | None, attempts: list[dict], prepared, messages: list) -> dict:
    scope = {"unresolved": [], "query_plan": plan.model_dump() if plan else None, "plan_attempts": attempts}
    return {"messages": messages, "prepared": prepared, "request_scope": scope}


def answer_with_plan(question: str, prepared: PreparedDataset | None, dataset: pd.DataFrame, model) -> dict | None:
    """Return the state update that answers the question or asks back, or None when another workflow should answer it."""
    frame = prepared.frame if prepared is not None else dataset
    if len(plan_prompt(question, frame)) > MAX_PROMPT_LENGTH:
        return None
    outcome = make_plan(question, frame, model)
    plan, attempts = outcome["plan"], outcome["attempts"]
    problems = attempts[-1]["problems"]
    chinese = is_chinese(question)
    if plan is not None:
        listed = plan.task == "list_rows" and plan.order != "none"
        if plan.other_requests or not (plan.task in {"aggregate", "knowledge", "unsupported"} or listed):
            return None
        if plan.task == "knowledge" and not problems or plan.unclear and DEFINITION.search(question):
            answer = model.invoke([SystemMessage(content=KNOWLEDGE_PROMPT), HumanMessage(content=question)]).text.strip()
            note = ("以下是模型自己的知识，不是从你的数据算出来的，可能有误。" if chinese
                    else "This is the model's own knowledge. It was not calculated from your data and may be wrong.")
            return make_state(plan, attempts, prepared, [AIMessage(content=f"*{note}*\n\n{answer}")])
        if plan.unclear:
            return make_state(plan, attempts, prepared, [ask_for_column(question, plan, frame, chinese)])
        if outcome["ready"] and (answered := calculated_answer(plan, attempts, prepared, frame, chinese)):
            return answered

    candidates = [QueryPlan(**attempt["plan"]) for attempt in attempts if attempt["plan"]]
    return make_state(plan, attempts, prepared, [ask_for_reading(question, candidates, frame, chinese)])


def calculated_answer(plan: QueryPlan, attempts: list[dict], prepared, frame: pd.DataFrame, chinese: bool) -> dict | None:
    """Run a plan and word its result. Return None when it cannot be calculated."""
    try:
        result = run_plan(plan, frame)
    except (ToolException, ValueError) as error:
        if str(error) != NO_ROWS:
            return None
        text = f"{describe_plan(plan, chinese)}\n\n" + ("没有符合条件的记录，所以没有结果。" if chinese else "No records match these conditions, so there is no result.")
        return make_state(plan, attempts, prepared, [AIMessage(content=text)])
    summary = describe_plan(plan, chinese)
    call = {"name": PLAN_TOOL, "args": {"summary": summary, "evidence": condition_evidence(plan, chinese), "plan": plan.model_dump()},
            "id": f"plan-{uuid4().hex}"}
    artifact = display_artifact(plan, result, len(frame))
    # A share filters only a part of the records, so its filters do not describe the working table.
    steps = filter_steps(plan, frame) if plan.compute == "none" else None
    after = apply_steps(prepared, frame, steps) if steps else prepared
    artifact["analysis_scope"] = {"rows": result["used"], "steps": list(after.steps) if after else []}
    reading = f"**{'我的理解：' if chinese else 'My reading:'}** {summary}"
    details = describe_result(plan, result, chinese)
    return make_state(plan, attempts, after, [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=f"{summary}\n{details}", name=PLAN_TOOL, tool_call_id=call["id"], artifact=artifact),
        AIMessage(content=f"{reading}\n\n{details}"),
    ])


def ask_back(text: str, question: str, options: list[dict]) -> AIMessage:
    listed = "\n".join(f"{number}. {option['label']}" for number, option in enumerate(options, 1))
    choice = {"question": question, "options": options}
    return AIMessage(content=f"{text}\n\n{listed}" if listed else text, response_metadata={"plan_choice": choice})


def ask_for_column(question: str, plan: QueryPlan, frame: pd.DataFrame, chinese: bool) -> AIMessage:
    """Name what the table lacks, and offer the numeric columns when one of them could replace it in the question."""
    missing = ("、" if chinese else ", ").join(plan.unclear)
    replaceable = len(plan.unclear) == 1 and plan.unclear[0] in question
    columns = [name for name, values in frame.items() if is_number_column(values) and not RECORD_ID.search(name)] if replaceable else []
    options = [{"label": f"改用「{name}」" if chinese else f"Use {name} instead", "answer": name, "replace": [plan.unclear[0], name]}
               for name in columns[:MAX_OPTIONS]]
    if options:
        text = (f"表里没有记录「{missing}」。要改用下面哪一列？都不合适的话，这个问题就算不了。" if chinese
                else f"The table does not record {missing}. Should I use one of these columns? If none fits, I cannot calculate this.")
    else:
        names = ("、" if chinese else ", ").join(map(str, frame.columns))
        text = (f"表里没有记录「{missing}」，所以这个问题算不了。现有的列是：{names}。" if chinese
                else f"The table does not record {missing}, so I cannot calculate this. Its columns are: {names}.")
    return ask_back(text, question, options)


def simpler_plan(plan: QueryPlan, question: str) -> QueryPlan:
    """Leave out filters whose words are not in the question, and a comparison that has nothing to compare."""
    asked = squeeze(question)
    filters = [item for item in plan.filters if item.values and squeeze(item.phrase) in asked]
    changes = {"filters": filters}
    if plan.compute == "difference" and len(plan.parts) != 2 and (plan.parts or not plan.group_by):
        changes.update(compute="none", parts=[])
    return plan.model_copy(update=changes)


def ask_for_reading(question: str, candidates: list[QueryPlan], frame: pd.DataFrame, chinese: bool) -> AIMessage:
    """Offer the readings that can be calculated, instead of guessing which one is meant."""
    options = {}
    # The last attempt is usually the best one. Each is also offered without the parts that the question does not support.
    for plan in [variant for plan in reversed(candidates) for variant in (simpler_plan(plan, question), plan)]:
        incomplete = plan.compute == "difference" and len(plan.parts) != 2 and not plan.group_by
        if plan.task in {"aggregate", "list_rows"} and not plan.unclear and not incomplete:
            try:
                run_plan(plan, frame)
                label = describe_plan(plan, chinese)
            except (IndexError, KeyError, TypeError, ToolException, ValueError):
                continue
            options.setdefault(label, {"label": label, "plan": plan.model_dump()})
    if options:
        text = "我不确定有没有理解对，先不给数字。你是指：" if chinese else "I am not sure that I understood, so I am not giving a number yet. Do you mean:"
    else:
        text = ("我没能确定这个问题要怎么算，所以先不给数字。请补充要看哪一列，算总和还是平均值，以及只看哪些记录。" if chinese
                else "I could not settle how to calculate this, so I am not giving a number yet. "
                     "Please name the column, whether you want a total or an average, and which records count.")
    return ask_back(text, question, list(options.values())[:MAX_OPTIONS])


def resume_choice(messages, prepared: PreparedDataset | None, dataset: pd.DataFrame, model) -> dict | None:
    """Continue the original question once the user has picked an option or added what was missing."""
    earlier = messages[-2] if len(messages) > 1 else None
    pending = earlier.response_metadata.get("plan_choice") if isinstance(earlier, AIMessage) else None
    if not pending:
        return None
    question, options = pending["question"], pending["options"]
    reply = messages[-1].text.strip().rstrip("。.!！").strip()
    chosen = next((option for option in options if reply in {option["label"].rstrip("。."), option.get("answer")}), None)
    if chosen is None and (number := re.fullmatch(r"(?:选|第|option )?\s*(\d)\s*(?:个|项|种)?", reply, re.I)) and 1 <= int(number[1]) <= len(options):
        chosen = options[int(number[1]) - 1]
    if chosen is None and len(options) == 1 and re.fullmatch(r"是|是的|对|对的|嗯|没错|yes|yeah|right|correct", reply, re.I):
        chosen = options[0]
    frame = prepared.frame if prepared is not None else dataset
    if chosen and "plan" in chosen:
        plan = QueryPlan(**chosen["plan"])
        return calculated_answer(plan, [{"plan": chosen["plan"], "problems": []}], prepared, frame, is_chinese(question))
    if chosen:
        return answer_with_plan(question.replace(*chosen["replace"]), prepared, dataset, model)
    if len(reply) <= 30 and not NEW_QUESTION.search(messages[-1].text):
        return answer_with_plan(f"{question}（{reply}）" if is_chinese(question) else f"{question} ({reply})", prepared, dataset, model)
    return None


def condition_evidence(plan: QueryPlan, chinese: bool) -> list[str]:
    """Pair each condition with the words of the question that it comes from."""
    if not plan.filters:
        return ["问题里没有识别到筛选条件，所以用了全部记录。" if chinese else "No condition was found in the question, so all records count."]
    return [f"原话“{item.phrase}” → {describe_filters([item], True)}" if chinese else f'"{item.phrase}" → {describe_filters([item], False)}'
            for item in plan.filters]
