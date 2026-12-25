"""Answer a question: read it into a query plan, calculate the plan, and word the result."""

import re
from dataclasses import replace
from uuid import uuid4

import pandas as pd
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.column_meanings import code_labels, explain_names, learn_code, learn_meanings, meaning_of, recall_meanings
from src.factor_answer import explain_failure, notify, predict, rank_factors
from src.follow_up import PLACE, Context, Reading, context_after, previous_context, read_question, scope_filters, settle_scope, without_scope
from src.plan_charts import can_draw, names_nothing, read_chart, stacks_up, suits_pie
from src.plan_executor import (
    NO_ROWS, describe_filters, describe_gaps, describe_plan, describe_result, filter_value, is_chinese, name_codes, run_plan, shown,
)
from src.query_plan import (
    EMPTY_OPERATORS, FUTURE, HIGHEST_FIRST, PREDICT, RATE, RECORD_ID, SHARE_OF_ALL, SHARE_WITHIN, STATED_METHODS, STATUS_NAME, Filter, Part, QueryPlan, code_columns,
    fit_columns, is_number_column, make_plan, share_labels, share_within, squeeze,
)
from src.question_shortcuts import ANOMALY, period_choices, rate_plan, repeat_plan, unusual_values
from src.question_words import TEXT_ONLY
from src.table_overview import asks_overview, describe_overview, first_questions
from src.table_work import REPEATED, describe_step, empty_columns, run_command, split_commands, split_formula
from src.tools.dataset import AnalysisError, PreparedDataset, date_values, finite_numbers
from src.tools.preprocessing import apply_step

PLAN_TOOL = "run_query_plan"
DEFINITION = re.compile(r"^(?:什么是|什么叫|解释一下|怎么理解)|是什么(?:意思)?[?？。]?$|是啥[?？]?$|怎么算[?？]?$|\bwhat does .+ mean\b|\bdefinition of\b", re.I)
KNOWLEDGE_PROMPT = """Answer the user's general question from your own knowledge, briefly and in the user's language.
You have not seen the user's table. Do not state or guess any figure from it. Say so when you are not sure."""
NEW_QUESTION = re.compile(r"[?？]|多少|哪|几|什么|吗|怎么|谁|\b(?:how|what|which|who|when|show|list)\b", re.I)
MAX_OPTIONS = 4
SHARE_WORDS = re.compile(r"占|比例|比重|率|主要|百分|几成|构成|\b(?:share|percent(?:age)?|proportion|fraction|rate|ratio|mostly)\b|%", re.I)
MAX_CODE_OPTIONS = 6
MAX_CODE_NAME = 20
STATE_WORD = re.compile(r"^(?:已|未|待|被|没)|(?:中|了)的?$|ed$", re.I)
COUNTING = re.compile(r"多少|几[个条单笔件]|\bhow many\b", re.I)
MONEY = re.compile(r"利润|毛利|收入|营收|营业额|销售额|业绩|成本|花费|费用|金额|价|薪|工资|奖金|\b(?:profits?|revenue|income|margins?|costs?|sales|earnings|amount|prices?|salary|pay|fees?|bonus)\b", re.I)
CHAT_PROMPT = """You help a person to analyze one table. Reply briefly, in their language, to what they said.
You can calculate totals, averages, counts, rankings, shares and comparisons, draw charts, find related columns, predict a number, and clean the table.
You have not calculated anything yet. Never state a figure or a finding about the data. When they want ideas, suggest questions that its columns can answer.

The columns are: """
PREVIEW = re.compile(
    r"(?:请(?:问)?\s*)?(?:我(?:想|能|可以)?\s*)?(?:能(?:不能|否)?|可以)?\s*(?:给我|帮我|让我)?\s*"
    r"(?:看(?:一下|一眼|看)?|查看(?:一下)?|浏览(?:一下)?|预览(?:一下)?|展示(?:一下)?|显示)\s*"
    r"(?:这个|这份|这张|当前|上传的|原始|的|\s)*(?:数据库|数据集|数据表|表格|数据行?|记录|表|csv(?:文件)?|前几行)"
    r"(?:吗|么|可以吗)?"
    r"|(?:preview|(?:(?:show|give) (?:me )?a preview)(?: of (?:the )?(?:data|dataset|table))?|(?:(?:can|could|may) (?:i|you) |please )?"
    r"(?:see|view|preview|show(?: me)?|(?:show|give) me a preview of) "
    r"(?:(?:the|this|my|your|current|uploaded) )*"
    r"(?:data(?:base|set)?|table|rows|records|csv(?: file)?))(?: now)?(?: please)?", re.I)
FIRST_ROWS = re.compile(r"(?:请|帮我|给我|我想)*(?:看(?:一下|看)?|查看|预览|展示|显示|列出)?(?:这张表|数据|表)?(?:的)?(?:前|头)\s*(\d+)\s*(?:行|条)(?:数据|记录)?|(?:show(?: me)? )?(?:the )?first (\d+) (?:rows|records)", re.I)
CURRENT_TABLE = re.compile(r"当前|筛选|\bcurrent\b", re.I)
NOT_A_RESULT = re.compile(r"^(?:并|然后|再|请|\s)*(?:解释|说明|指出|总结|分析(?:一下)?(?:原因|$)|给出(?:结论|建议)|描述|\b(?:explain|describe|interpret|summari[sz]e)\b)", re.I)
MAX_FURTHER_REQUESTS = 3
EACH_GROUP = re.compile(r"^(?:各|每)", re.I)
STANDING_RANGE = re.compile(r"(?:(?:接下来|后面|以后)(?:都|就)?)?(?:只看|只要|只保留|只分析|只留)(?!.*(?:多少|哪|几|什么|吗|平均|总和|最))[^，,。？?]{1,20}|(?:from now on )?(?:only|just)(?: look at| show| keep)? [^,.?]{1,30}", re.I)
ADVICE = re.compile(r"(?:请|能不能|可以|再)*(?:给我?|提|有(?:没有)?)(?:一?些|点|几[个条])?(?:什么)?建议(?:吗)?|(?:我)?(?:应该|该)(?:怎么办|怎么做)|(?:any|give me(?: some)?) (?:advice|suggestions|recommendations)|what should i do", re.I)
ABILITIES = re.compile(r"(?:你(?:都|还)?(?:能|会|可以)(?:帮我)?(?:做|干)?(?:些)?(?:什么|啥|哪些(?:事|分析)?)|(?:怎么|如何)(?:用你|使用你?)|你是谁|你有(?:什么|哪些)功能)(?:呀|啊|呢)?|what can you do(?: for me)?|how do i use (?:you|this)|who are you|help", re.I)
LISTED_METHODS = {**STATED_METHODS, "max": re.compile(r"最大值|最高值|\bmaximum\b", re.I), "min": re.compile(r"最小值|最低值|\bminimum\b", re.I)}
SEPARATE_REQUEST = re.compile(r"[,，。;；?？\s]*(?:另外|此外|还有就是|顺便(?:问一下|看看)?)[,，\s]*|[?？;；]\s*(?=.)|\.?\s+(?:also|in addition),?\s+|,?\s+and (?=(?:what|how|which|who)\b)", re.I)
MAX_BREAKDOWN_GROUPS = 12
SMALL_TALK = re.compile(r"你好|您好|谢|再见|算了|不用|取消|好的|(?:hello|hi|hey|thanks|thank you|bye|never ?mind|cancel|ok)\b", re.I)
KEEP_REPLY = re.compile(r"沿用|接着(?:刚才|上面)|(?:上一句|刚才|之前)的范围|keep|same", re.I)
WIDE_REPLY = re.compile(r"(?:看|算|按|用|要)?(?:全部|所有|整体|全体)(?:的|人|记录|数据|都算)*|都算|不限|(?:all|everyone|everything|the whole table)", re.I)


def filter_steps(plan: QueryPlan) -> list[dict]:
    """Express the plan's filters as filter_rows steps, so that the selected records can be shown and saved."""
    if plan.distinct:
        return []
    # A share filters only a part of the records, and a prediction describes one case, so their own filters do not select records.
    filters = [*plan.scope, *(plan.filters if plan.compute == "none" and plan.task != "prediction" else [])]
    return [{"column_name": item.column, "operator": item.operator, "value": filter_value(item)} for item in filters]


def apply_filters(prepared: PreparedDataset | None, frame: pd.DataFrame, steps: list[dict]) -> PreparedDataset | None:
    for step in steps:
        prepared = apply_step(prepared, frame, "filter_rows", step)
    return prepared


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


def make_state(plan: QueryPlan | None, attempts: list[dict], prepared, messages: list, context: Context) -> dict:
    # The next question may continue from this answer.
    metadata = {**messages[-1].response_metadata, "plan_context": context.dump()}
    messages[-1] = messages[-1].model_copy(update={"response_metadata": metadata})
    return {"messages": messages, "prepared": prepared, "plan_record": {"plan": plan.model_dump() if plan else None, "attempts": attempts}}


def answer_question(messages, prepared: PreparedDataset | None, dataset: pd.DataFrame, model) -> dict:
    """Continue a pending choice, change the table, or answer a new question.

    prepared holds the selected and cleaned table, without the filters of the previous question.
    """
    recall_meanings(dataset)
    if prepared is not None:
        prepared.frame.attrs.update({key: value for key, value in dataset.attrs.items() if key != "repeated"})
    pending = messages[-2].response_metadata.get("plan_choice") if len(messages) > 1 and isinstance(messages[-2], AIMessage) else None
    offered = {option["label"].rstrip("。.") for option in (pending or {}).get("options", [])}
    reply = messages[-1].text.strip()
    asks_for_change = pending and reply.rstrip("。.") not in offered and changes_table(reply, prepared.frame if prepared is not None else dataset)
    if not asks_for_change and (answered := resume_choice(messages, prepared, dataset, model)):
        answered["resumed"] = True
        return answer_further(answered, [*answered.pop("further", []), *(pending or {}).get("further", [])], prepared, dataset, model)
    frame = prepared.frame if prepared is not None else dataset
    commands, question = split_commands(messages[-1].text, frame)
    formula, question = split_formula(question, frame)
    if not commands and not formula:
        first, *others = split_requests(question)
        answered = answer_one(first, prepared, dataset, model, messages[:-1])
        return answer_further(answered, [*answered.pop("further", []), *others], prepared, dataset, model)

    chinese = is_chinese(messages[-1].text, frame)
    changed = change_table([*commands, *([formula] if formula else [])], prepared, dataset, chinese)
    if changed["plan_record"]["plan"] is None and "plan_choice" in changed["messages"][-1].response_metadata or not question:
        if question:
            changed["messages"][-1].response_metadata["plan_choice"]["further"] = [question]
        return changed
    return answer_further(changed, split_requests(question), changed["prepared"], dataset, model)


def changes_table(text: str, frame: pd.DataFrame) -> bool:
    return bool(split_commands(text, frame)[0] or split_formula(text, frame)[0])


def split_requests(question: str) -> list[str]:
    """Separate questions that stand side by side, such as "平均工资是多少？另外哪个城市人最多"."""
    parts = [part.strip() for part in SEPARATE_REQUEST.split(question) if part.strip()]
    return parts if len(parts) > 1 and all(NEW_QUESTION.search(f"{part}") and len(part) >= 4 for part in parts) else [question]


def answer_further(state: dict, requests: list, prepared, dataset: pd.DataFrame, model) -> dict:
    """Answer what else the question asks for, one result after the other, for the same records."""
    for at, request in enumerate(requests[:MAX_FURTHER_REQUESTS]):
        last = state["messages"][-1]
        if choice := last.response_metadata.get("plan_choice"):
            choice["further"] = requests[at:]
            break
        frame = prepared.frame if prepared is not None else dataset
        if isinstance(request, dict):
            plan = QueryPlan(**request)
            context = previous_context([last])
            answered = calculated_answer(plan, [{"plan": request, "problems": []}], prepared, frame, is_chinese(last.text.split("**")[0] or last.text, frame), kept=context.kept)
        else:
            answered = answer_one(request, prepared, dataset, model, [last], same_records=True)
        answered.pop("further", None)
        state = joined(state, answered)
    return state


def joined(first: dict, second: dict) -> dict:
    """Put two answers into one reply."""
    before, after = first["messages"][-1], second["messages"][-1]
    metadata = dict(after.response_metadata)
    if "plan_choice" in metadata:
        metadata["plan_choice"] = {**metadata["plan_choice"], "text": f"{before.text}\n\n---\n\n{metadata['plan_choice']['text']}"}
    else:
        steps = [*before.response_metadata.get("plan_next", [])[:2], *metadata.get("plan_next", [])[:2]]
        metadata["plan_next"] = list({step["label"]: step for step in steps}.values())
    text = AIMessage(content=f"{before.text}\n\n---\n\n{after.text}", response_metadata=metadata)
    record = {"plan": first["plan_record"]["plan"] or second["plan_record"]["plan"], "attempts": [*first["plan_record"]["attempts"], *second["plan_record"]["attempts"]]}
    return {**first, "messages": [*first["messages"][:-1], *second["messages"][:-1], text], "prepared": second["prepared"], "plan_record": record}


def change_table(commands: list[dict], prepared: PreparedDataset | None, dataset: pd.DataFrame, chinese: bool) -> dict:
    """Clean or extend the working table. The file and the original table stay as they are."""
    messages, notes = [], []
    for command in commands:
        frame = prepared.frame if prepared is not None else dataset
        if "restore" in command:
            prepared = None
            notes.append(f"已回到原来的表，共 **{len(dataset):,}** 条记录。" if chinese else f"Back to the original table with **{len(dataset):,}** records.")
            continue
        if "choose_empty" in command or "fill" in command:
            gaps = empty_columns(frame)
            if not gaps:
                notes.append("这张表没有空缺。" if chinese else "Nothing is missing in this table.")
                continue
            if len(gaps) > 1 or "fill" in command:
                return make_state(None, [], prepared, [*messages, ask_for_gaps(gaps, frame, "fill" in command, chinese)], Context())
            command = {"tool": "drop_missing", "parameters": {"columns": list(gaps)}}
        try:
            changed = run_command(command, prepared, dataset)
        except AnalysisError:
            notes.append("这一列没有一个值能这样转换，所以没有改。" if chinese else "No value of this column can be converted, so nothing changed.")
            continue
        if changed.frame.empty:
            notes.append("这样做会一条记录都不剩，所以没有改。" if chinese else "This would leave no records, so nothing changed.")
            continue
        prepared = changed
        step = prepared.steps[-1]
        call = {"name": step["tool"], "args": step["parameters"], "id": f"table-{uuid4().hex}"}
        messages += [AIMessage(content="", tool_calls=[call]), ToolMessage(
            content=step["detail"], name=step["tool"], tool_call_id=call["id"], artifact={"row_change": {"before": step["rows_before"], "after": step["rows_after"]}})]
        notes.append(explain_names(describe_step(step, chinese), frame, chinese))
    if any(message.artifact["row_change"]["before"] != message.artifact["row_change"]["after"] or message.name in {"add_column", "convert_column"} for message in messages if isinstance(message, ToolMessage)):
        notes.append("后面的问题都用这张整理后的表，原文件没有改。想撤销就说“恢复原始数据”。" if chinese
                     else 'The next questions use this version. Your file is unchanged. Say "restore the original data" to undo this.')
    return make_state(None, [], prepared, [*messages, AIMessage(content="\n\n".join(notes))], Context())


def ask_for_gaps(gaps: dict[str, int], frame: pd.DataFrame, fill: bool, chinese: bool) -> AIMessage:
    """Let the user say which gaps matter, since removing every incomplete record often leaves little."""
    complete = len(frame.dropna())
    options = [{"label": f"删掉没有填「{name}」的 {count:,} 条" if chinese else f"Remove {count:,} records without {name}", "work": {"tool": "drop_missing", "parameters": {"columns": [name]}}}
               for name, count in sorted(gaps.items(), key=lambda item: -item[1])[:MAX_OPTIONS] if count < len(frame)]
    if complete and len(gaps) > 1:
        options.append({"label": f"只留每一列都填了的 {complete:,} 条" if chinese else f"Keep only the {complete:,} complete records",
                        "work": {"tool": "drop_missing", "parameters": {"columns": list(gaps)}}})
    if fill:
        text = ("我不会往空着的地方填数，因为填进去的数不是真的，会影响后面的结果。计算时空着的会自动跳过，我也会告诉你跳过了几条。要直接删掉的话，点下面一个：" if chinese
                else "I do not fill gaps, because invented values change the results. Calculations skip them and say how many. To remove such records instead, pick one:")
    else:
        text = "有好几列都有空缺，你想按哪一列来删？" if chinese else "Several columns have gaps. Which one matters?"
    return ask_back(text, text, options, frame)


def answer_one(question: str, prepared: PreparedDataset | None, dataset: pd.DataFrame, model, earlier: list, *, same_records: bool = False) -> dict:
    """Answer a single question. With same_records it belongs to the previous one and covers the same records."""
    answered = read_and_answer(question, prepared, dataset, model, earlier, same_records=same_records)
    metadata = answered["messages"][-1].response_metadata
    if STANDING_RANGE.fullmatch(question.strip().rstrip("。.!！?？ ")) and answered["plan_record"]["plan"] and "plan_choice" not in metadata:
        metadata["plan_context"]["kept"] = True  # "只看华东的" is meant for the following questions as well.
    return answered


def read_and_answer(question: str, prepared: PreparedDataset | None, dataset: pd.DataFrame, model, earlier: list, *, same_records: bool) -> dict:
    frame = prepared.frame if prepared is not None else dataset
    context = previous_context(earlier)
    plain = question.strip().rstrip("。.!！?？ ")
    if REPEATED.fullmatch(plain):
        return count_repeated(prepared, frame, is_chinese(question, frame))
    if asks_overview(question):
        return table_overview(question, prepared, dataset, model)
    learn_meanings(dataset, model)
    frame.attrs["meanings"] = dataset.attrs["meanings"]
    if ABILITIES.fullmatch(plain):
        return describe_abilities(prepared, frame, is_chinese(question, frame), context)
    if ADVICE.fullmatch(plain):
        chinese = is_chinese(question, frame)
        text = ("我只负责把数字算准，怎么做要由你来定。可以先看看这几项，通常能看出该从哪里入手：" if chinese
                else "I calculate the numbers, and the decision is yours. These usually show where to start:")
        return make_state(None, [], prepared, [AIMessage(content=text, response_metadata={"plan_next": suggested_steps(frame, chinese)})], context)
    first = FIRST_ROWS.fullmatch(plain)
    if first or PREVIEW.fullmatch(plain):
        listed = QueryPlan(understanding=question, task="list_rows", limit=int(first[1] or first[2]) if first else None)
        return finish_plan(question, listed, [{"plan": listed.model_dump(), "problems": []}],
                           Reading(question, context, "keep") if CURRENT_TABLE.search(plain) else Reading(question, Context()), prepared, frame)
    asked, chart = read_chart(question)
    if chart and names_nothing(asked):
        return draw_previous(question, chart, earlier, context, prepared, frame)
    question, periods = period_choices(asked, frame)
    pending = earlier[-1].response_metadata.get("plan_choice") if earlier else None
    if pending and pending["options"] and (pronoun := PLACE.match(question.strip())):
        # The answer that the pronoun refers to does not exist yet.
        chinese = is_chinese(question, frame)
        text = (f"「{pronoun[0].removesuffix('的')}」要等上一个问题有了结果才知道指什么。请先点一个：" if chinese
                else f'"{pronoun[0]}" depends on the previous question, which is still open. Please pick one first:')
        message = ask_back(text, pending["question"], pending["options"], frame, pending["scope"])
        return make_state(None, [], prepared, [message], context)
    if periods:
        return with_chart(ask_for_period(question, periods, prepared, frame), chart)
    if answered := answer_directly(question, prepared, frame, chart):
        return answered
    reading = read_question(question, context, frame, model)
    if reading is None:
        chinese = is_chinese(question, frame)
        text = "你想接着看什么？可以说一个指标，例如“平均值呢”，或者一个范围，例如“那华东呢”。" if chinese else "What should I look at next? Name a measure or a group."
        return make_state(None, [], prepared, [ask_back(text, question, [], frame)], context)
    reading = replace(reading, chart=chart, scope="keep" if same_records and reading.scope == "open" else reading.scope)
    if reading.plan is not None:
        plan = reading.plan.model_copy(update={"chart": chart}) if chart else reading.plan
        return with_place(finish_plan(question, plan, [{"plan": plan.model_dump(), "problems": []}], reading, prepared, frame), reading.place, is_chinese(question, frame))
    return answer_with_plan(question, prepared, dataset, model, reading=reading)


def with_place(state: dict, place: int, chinese: bool) -> dict:
    """Name the place that was asked for, above the ranking."""
    groups = next((message.artifact.get("group_summary", {}).get("groups", []) for message in state["messages"] if isinstance(message, ToolMessage)), [])
    if 1 < place <= len(groups):
        found, answer = groups[place - 1], state["messages"][-1]
        line = f"第 {place} 名是 **{found['group']}：{shown(found['value'])}**。" if chinese else f"Number {place} is **{found['group']}: {shown(found['value'])}**."
        state["messages"][-1] = answer.model_copy(update={"content": f"{line}\n\n{answer.text}"})
    return state


def describe_abilities(prepared, frame: pd.DataFrame, chinese: bool, context: Context) -> dict:
    text = ("""我可以帮你看这张表：

- **算数**：总和、平均值、占比、两组或两年相差多少
- **排名和走势**：哪个最高、每个月怎么变化
- **画图**：柱状图、折线图、饼图、分布图、散点图
- **找关系和预测**：哪些列影响某个数字，这个数字能不能预测
- **整理表格**：去掉重复、删掉没填的、用公式加一列

直接用平常的话问就行，也可以先点一个试试：""" if chinese else """I can help you with this table:

- **Calculate** totals, averages, shares, and differences between groups or years
- **Rank and follow** what is highest, and how it changes per month
- **Draw** bars, lines, pies, distributions, and scatter plots
- **Relate and predict** which columns influence a number, and whether it can be predicted
- **Clean** repeated or incomplete rows, and add a column from a formula

Just ask in your own words, or try one of these:""")
    return make_state(None, [], prepared, [AIMessage(content=text, response_metadata={"plan_next": suggested_steps(frame, chinese)})], context)


def with_chart(state: dict, chart: str) -> dict:
    """Remember the requested chart while the user picks an option."""
    if choice := state["messages"][-1].response_metadata.get("plan_choice"):
        choice["chart"] = chart
    return state


def count_repeated(prepared, frame: pd.DataFrame, chinese: bool) -> dict:
    repeated = int(frame.duplicated().sum())
    if not repeated:
        text = "没有完全一样的行。" if chinese else "No two rows are exactly the same."
        return make_state(None, [], prepared, [AIMessage(content=text)], Context())
    text = (f"有 **{repeated:,}** 行和别的行完全一样，占 {repeated / len(frame):.1%}。可能是重复导出，也可能真的发生了多次，要你来判断。" if chinese
            else f"**{repeated:,}** rows are exact copies of others, {repeated / len(frame):.1%} of the table. They may be exported twice or may really have happened twice.")
    remove = {"label": f"去掉这 {repeated:,} 行" if chinese else f"Remove these {repeated:,} rows", "work": {"tool": "drop_duplicates", "parameters": {"columns": None}}}
    return make_state(None, [], prepared, [AIMessage(content=text, response_metadata={"plan_next": [remove]})], Context())


def draw_previous(question: str, chart: str, earlier: list, context: Context, prepared, frame: pd.DataFrame) -> dict:
    """Draw the previous answer, or offer something to draw when there is none."""
    chinese = is_chinese(question, frame)
    offered = [step for step in earlier[-1].response_metadata.get("plan_next", []) if step.get("plan", {}).get("chart")] if earlier else []
    if context.plan and context.plan.task in {"aggregate", "list_rows", "relationship", "distribution_chart"}:
        plan = context.plan.model_copy(update={"chart": chart})
        if not can_draw(plan, run_plan(plan, frame)) and (divided := broken_down(plan, frame)):
            plan = divided
        return calculated_answer(plan, [{"plan": plan.model_dump(), "problems": []}], prepared, frame, chinese, kept=context.kept, other=without_scope(plan))
    if offered:
        return chosen_answer(offered[0], prepared, frame, chinese)
    plans = [plan.model_copy(update={"chart": chart}) for plan in first_questions(frame)]
    options = [{"label": describe_plan(plan, chinese).rstrip("。."), "plan": plan.model_dump(), "keep": False} for plan in plans]
    text = "想画什么？可以点一个，也可以直接说，例如“画各地区的销售额”。" if chinese else "What should the chart show? Pick one, or describe it."
    return make_state(None, [], prepared, [ask_back(text, question, options, frame)], Context())


def ask_for_period(question: str, periods: list, prepared, frame: pd.DataFrame) -> dict:
    """The data ends before the period that a word such as 去年 names, so let the user say what it stands for."""
    chinese = is_chinese(question, frame)
    dates = [found.max() for _, values in frame.items() if (found := date_values(values)) is not None]
    text = (f"数据只到 {max(dates):%Y-%m-%d}，按今天的日期算就没有数据了。你想看哪一段？点一个就行。" if chinese
            else f"The data ends on {max(dates):%Y-%m-%d}, so these words cannot be read from today's date. Which period do you mean?")
    options = [{"label": label, "replace": pairs} for label, pairs in periods]
    return make_state(None, [], prepared, [ask_back(text, question, options, frame)], Context())


def answer_directly(question: str, prepared, frame: pd.DataFrame, chart: str = "") -> dict | None:
    """Answer the questions that the table's codes and numbers settle without a model."""
    chinese, everything = is_chinese(question, frame), Reading(question, Context())
    if rate := rate_plan(question, frame):
        if isinstance(rate, str):
            column = next(name for name in code_columns(frame) if STATUS_NAME.search(f"{name} {meaning_of(frame, name, True)} {meaning_of(frame, name, False)}"))
            return make_state(None, [], prepared, [ask_for_rate(question, rate, column, code_columns(frame)[column], frame, chinese, "open")], Context())
        rate = rate.model_copy(update={"chart": chart})
        return finish_plan(question, rate, [{"plan": rate.model_dump(), "problems": []}], everything, prepared, frame, chinese=chinese)
    if repeats := repeat_plan(question, frame):
        return finish_plan(question, repeats, [{"plan": repeats.model_dump(), "problems": []}], everything, prepared, frame, chinese=chinese)
    if len(question) > 25 or not (found := unusual_values(question, frame)):
        return None
    plan, column, lower, upper, below, above = found
    usual = f"{max(lower, float(finite_numbers(frame[column]).min())):,.10g} – {min(upper, float(finite_numbers(frame[column]).max())):,.10g}"
    if chinese:
        note = f"“{ANOMALY.search(question)[0]}”没有统一标准，我用的是常见的四分位法：「{column}」的正常范围大约是 {usual}。"
        note += f"高于它的有 {above:,} 条，低于它的有 {below:,} 条。这些不一定是错的，建议挑几条核对。" if plan else "没有记录超出这个范围。"
    else:
        note = f"There is no fixed rule for unusual values. By the common quartile rule, {column} is usually within {usual}. "
        note += f"{above:,} records are above it and {below:,} below. They are not necessarily wrong, so check a few." if plan else "No record is outside it."
    note = explain_names(note, frame, chinese)
    if plan is None:
        return make_state(None, [], prepared, [AIMessage(content=note)], Context())
    answered = calculated_answer(plan, [{"plan": plan.model_dump(), "problems": []}], prepared, frame, chinese, note=note)
    # The next question is about all records again, not only about the unusual ones.
    return make_state(plan, answered["plan_record"]["attempts"], prepared, answered["messages"], Context())


def suggested_steps(frame: pd.DataFrame, chinese: bool) -> list[dict]:
    return [{"label": explain_names(describe_plan(plan, chinese), frame, chinese).rstrip("。."), "plan": plan.model_dump(), "keep": False} for plan in first_questions(frame)]


def table_overview(question: str, prepared: PreparedDataset | None, dataset: pd.DataFrame, model) -> dict:
    """Describe the whole table, and offer a few first calculations."""
    learn_meanings(dataset, model)
    frame = prepared.frame if prepared is not None else dataset
    frame.attrs["meanings"] = dataset.attrs["meanings"]
    chinese = is_chinese(question, frame)
    message = AIMessage(content=describe_overview(frame, chinese), response_metadata={"plan_next": suggested_steps(frame, chinese)})
    return make_state(None, [], prepared, [message], Context())


def answer_with_plan(question: str, prepared: PreparedDataset | None, dataset: pd.DataFrame, model, *, reading: Reading | None = None) -> dict:
    """Let the model fill in a plan, and answer it once it passes the checks. Otherwise ask back.

    The state holds under "further" what else the question asks for.
    """
    reading = reading or Reading(question, Context())
    return with_chart(planned_answer(reading.text, prepared, dataset, model, reading), reading.chart)


def planned_answer(question: str, prepared, dataset: pd.DataFrame, model, reading: Reading) -> dict:
    frame = prepared.frame if prepared is not None else dataset
    chinese = is_chinese(question, frame)
    narrow = fit_columns(question, frame)
    if narrow is None:
        text = "这个问题太长了，我一次读不完。请拆成几个短一点的问题。" if chinese else "This question is too long for me to read at once. Please split it up."
        return make_state(None, [], prepared, [AIMessage(content=text)], reading.context)
    notify({"event": "plan_progress", "stage": "read"})
    outcome = make_plan(question, narrow, model)
    plan, attempts = outcome["plan"], outcome["attempts"]
    problems = attempts[-1]["problems"]
    for attempt in attempts:
        if attempt["plan"]:
            attempt["plan"].update(chart=reading.chart, asked=question)
    if plan is not None:
        chart = reading.chart or ("auto" if plan.task == "distribution_chart" and not TEXT_ONLY.search(question) else "")
        plan = plan.model_copy(update={"chart": chart, "asked": question})
        if plan.task == "knowledge" and not problems or plan.unclear and DEFINITION.search(question) and not re.search(r"分别|各自|每", question):
            answer = model.invoke([SystemMessage(content=KNOWLEDGE_PROMPT), HumanMessage(content=question)]).text.strip()
            note = ("以下是模型自己的知识，不是从你的数据算出来的，可能有误。" if chinese
                    else "This is the model's own knowledge. It was not calculated from your data and may be wrong.")
            return make_state(plan, attempts, prepared, [AIMessage(content=f"*{note}*\n\n{answer}")], replace(reading.context, kept=False))
        if plan.task == "chat" and not problems:
            answer = model.invoke([SystemMessage(content=CHAT_PROMPT + ", ".join(map(str, narrow.columns))), HumanMessage(content=question)]).text.strip()
            message = AIMessage(content=answer, response_metadata={"plan_next": suggested_steps(frame, chinese)})
            return make_state(plan, attempts, prepared, [message], reading.context)
        if plan.unclear:
            return make_state(plan, attempts, prepared, [ask_for_column(question, plan, frame, chinese, reading.scope)], reading.context)
        if outcome["ready"]:
            plan, further = further_requests(plan, question)
            return {**ready_answer(question, plan, attempts, reading, prepared, frame, chinese), "further": further}

    candidates = [QueryPlan(**attempt["plan"]) for attempt in attempts if attempt["plan"]]
    return make_state(plan, attempts, prepared, [ask_for_reading(question, candidates, frame, chinese, reading.scope)], reading.context)


def ready_answer(question: str, plan: QueryPlan, attempts: list[dict], reading: Reading, prepared, frame: pd.DataFrame, chinese: bool) -> dict:
    """Calculate a checked plan, unless a code or a share still has two readings."""
    if plan.task == "prediction" and FUTURE.search(question):
        return cannot_foresee(plan, attempts, prepared, frame, chinese, reading.context)
    if unexplained := unexplained_code(question, plan, frame):
        return make_state(plan, attempts, prepared, [ask_for_code(question, plan, unexplained, frame, chinese, reading.scope)], reading.context)
    if readings := share_readings(question, plan):
        text = "这个比例是占谁的？点一个就行。" if chinese else "A share of which records?"
        options = [{"label": describe_plan(item, chinese), "plan": item.model_dump()} for item in readings]
        return make_state(plan, attempts, prepared, [ask_back(text, question, options, frame, reading.scope)], reading.context)
    return finish_plan(question, plan, attempts, reading, prepared, frame, chinese=chinese)


def further_requests(plan: QueryPlan, question: str) -> tuple[QueryPlan, list]:
    """Separate the other results that a question asks for from the one that the plan gives."""
    requests = [text for text in plan.other_requests if text.strip() and not NOT_A_RESULT.search(text) and not names_nothing(read_chart(text)[0])]
    named = [text for text in requests if not (plan.group_by and re.search(r"哪|谁|which", text, re.I) and HIGHEST_FIRST.search(text))]
    changes = {"other_requests": []}
    if plan.group_by and plan.order == "none" and plan.time_grain == "none" and HIGHEST_FIRST.search(question):
        changes["order"] = "highest_first"  # The list then answers which one is highest as well.
    plan = plan.model_copy(update=changes)
    stated = [method for method, pattern in LISTED_METHODS.items() if pattern.search(question)]
    if not named and plan.task == "aggregate" and plan.compute == "none" and plan.value_column and len(stated) > 1 and plan.method in stated:
        named = [plan.model_copy(update={"method": method}).model_dump() for method in stated if method != plan.method]
    return plan, named


def cannot_foresee(plan: QueryPlan, attempts: list[dict], prepared, frame: pd.DataFrame, chinese: bool, context: Context) -> dict:
    """A regression on other columns says nothing about next month, so show the development so far instead."""
    dates = [name for name in frame if date_values(frame[name]) is not None]
    text = "我还不会预测以后的数字，只能根据其他列估计一条记录的数值。" if chinese else "I cannot forecast the future yet. I can only estimate one record from its other columns."
    steps = []
    if dates:
        text += "可以先看看到目前为止的走势，再自己判断。" if chinese else " The development so far may help you to judge."
        trend = QueryPlan(understanding=plan.understanding, task="aggregate", method="sum", value_column=plan.value_column, group_by=dates[0], time_grain="month", chart="line")
        steps = [{"label": f"看每个月的{'「' + plan.value_column + '」总和'}" if chinese else f"Show {plan.value_column} per month", "plan": trend.model_dump(), "keep": False}]
    for step in steps:
        step["label"] = explain_names(step["label"], frame, chinese)
    return make_state(plan, attempts, prepared, [AIMessage(content=text, response_metadata={"plan_next": steps})], context)


def finish_plan(question: str, plan: QueryPlan, attempts: list[dict], reading: Reading, prepared, frame: pd.DataFrame,
                *, chinese: bool | None = None) -> dict:
    """Settle which records a checked plan covers, then calculate it. Ask when the question leaves the records open."""
    chinese = is_chinese(question, frame) if chinese is None else chinese
    previous = reading.context.plan
    if previous and previous.distinct:
        plan = plan.model_copy(update={"distinct": True})
    if (reading.shortened and previous and previous.group_by and previous.compute == "none" and plan.compute == "none"
            and not (plan.group_by or plan.filters) and plan.task == previous.task == "aggregate"):
        # "那平均工资呢" after a table per department changes what is measured, not the grouping.
        grouped = previous.model_copy(deep=True, update={"method": plan.method, "value_column": plan.value_column})
        winner = reading.context.winner
        if winner is None:
            return calculated_answer(grouped, attempts, prepared, frame, chinese, kept=reading.context.kept, other=without_scope(grouped))
        single = plan.model_copy(deep=True, update={"scope": [*reading.context.filters, winner]})
        text = "你想看哪一种？点一个就行。" if chinese else "Which one do you mean?"
        options = [{"label": describe_plan(item, chinese), "plan": item.model_dump(), "keep": bool(item.scope)} for item in (single, grouped)]
        return make_state(plan, attempts, prepared, [ask_back(text, question, options, frame)], reading.context)
    chosen, other = settle_scope(plan, reading, frame)
    if chosen is None:
        return make_state(plan, attempts, prepared, [ask_for_scope(question, other, plan, frame, chinese)], replace(reading.context, plan=other))
    return calculated_answer(chosen, attempts, prepared, frame, chinese, kept=reading.context.kept, other=other)


def calculated_answer(plan: QueryPlan, attempts: list[dict], prepared, frame: pd.DataFrame, chinese: bool, *,
                      kept: bool = False, other: QueryPlan | None = None, note: str = "") -> dict:
    """Run a plan and word its result."""
    notify({"event": "plan_progress", "stage": "calculate", "detail": explain_names(describe_plan(plan, chinese), frame, chinese)})
    if plan.task in {"factors", "prediction"}:
        return factor_state(plan, attempts, prepared, frame, chinese, kept=kept)
    summary = describe_plan(plan, chinese)
    reading = f"**{'我的理解：' if chinese else 'My reading:'}** {summary}"
    if plan.scope:
        columns = [f"「{item.column}」" if chinese else item.column for item in plan.scope]
        reading += f"{'、'.join(columns)}的条件沿用自前面的问题。" if chinese else f" The condition on {' and '.join(columns)} comes from the earlier question."
    try:
        result = run_plan(plan, frame)
    except ValueError as error:
        if str(error) != NO_ROWS:
            text = (f"这个算不出来：{summary}可能是数值都为 0，或者这两列没法这样比较。换个问法试试。" if chinese
                    else f"This cannot be calculated: {summary} The values may add up to zero, or the columns cannot be compared. Try another question.")
            return make_state(plan, attempts, prepared, [AIMessage(content=explain_names(text, frame, chinese))], Context(plan.scope, kept=kept and bool(plan.scope)))
        reading = explain_names(reading, frame, chinese)
        text = f"{'没有符合条件的记录，所以没有结果。' if chinese else 'No records match these conditions, so there is no result.'}\n\n{reading}"
        message = AIMessage(content=text, response_metadata={"plan_next": next_steps(plan, None, frame, other, chinese, kept)})
        return make_state(plan, attempts, prepared, [message], context_after(plan, None, frame, kept=kept))
    call = {"name": PLAN_TOOL, "args": {"summary": summary, "evidence": condition_evidence(plan, chinese), "plan": plan.model_dump()},
            "id": f"plan-{uuid4().hex}"}
    result = name_codes(result, plan, frame)
    artifact = display_artifact(plan, result, len(frame))
    after = apply_filters(prepared, frame, filter_steps(plan))
    artifact["analysis_scope"] = {"rows": result["used"], "steps": list(after.steps) if after else []}
    details = describe_result(plan, result, chinese)
    if result["kind"] != "rows" and not (plan.method == "count" and result["kind"] == "number" and "parts" not in result):
        reading += f"用到 {result['used']:,} 条记录。" if chinese else f" It uses {result['used']:,} records."
    if result["kind"] != "rows" and (gaps := describe_gaps(plan, frame, chinese)):
        reading += f"\n\n**{'注意：' if chinese else 'Note:'}** {gaps}"
    if plan.chart and can_draw(plan, result):
        artifact["chart"] = {"plan": plan.model_dump(), "chinese": chinese}
        if plan.chart == "pie" and not suits_pie(plan, result):
            reading += "\n\n饼图只适合看几个部分各占整体多少，这里不是，所以换成了更合适的图。" if chinese else "\n\nA pie shows how a few parts make up a whole, which does not fit here, so I used another chart."
        if stacks_up(result):
            first = result["columns"][0]
            reading += (f"\n\n「{first}」只有 {result['levels']} 种取值，画散点图点会叠在一起，所以换成了箱线图：箱子是中间一半的记录，横线是中位数。" if chinese
                        else f"\n\n{first} has only {result['levels']} different values, so points would hide each other. The boxes show the middle half of the records, and the line is the median.")
    elif plan.chart:
        reading += "\n\n结果只有一个数，没法画成图。" if chinese else "\n\nA single number cannot be drawn."
    if plan.scope:
        # A range from an earlier question changes the numbers, so it stands above them.
        carried = describe_filters(plan.scope, chinese)
        details = f"（还是只看{carried}的记录）\n\n{details}" if chinese else f"(Still only records where {carried}.)\n\n{details}"
    summary, details, reading = (explain_names(text, frame, chinese) for text in (summary, details, reading))
    call["args"].update(summary=summary, evidence=[explain_names(text, frame, chinese) for text in call["args"]["evidence"]])
    return make_state(plan, attempts, after, [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=f"{summary}\n{details}", name=PLAN_TOOL, tool_call_id=call["id"], artifact=artifact),
        AIMessage(content="\n\n".join(filter(None, [note, details, reading])), response_metadata={"plan_next": next_steps(plan, result, frame, other, chinese, kept)}),
    ], context_after(plan, result, frame, kept=kept))


def factor_state(plan: QueryPlan, attempts: list[dict], prepared, frame: pd.DataFrame, chinese: bool, *, kept: bool) -> dict:
    """Answer what influences a number, or predict it."""
    asked = plan.asked or plan.understanding
    after = apply_filters(prepared, frame, filter_steps(plan))
    context = context_after(plan, None, frame, kept=kept)
    try:
        found = (predict if plan.task == "prediction" else rank_factors)(plan, asked, frame, chinese)
    except AnalysisError as error:
        text = explain_names(explain_failure(error, plan, chinese), frame, chinese)
        return make_state(plan, attempts, after, [AIMessage(content=text)], context)
    steps = []
    for name in found.pending[:2]:
        steps.append((f"把「{name}」也算进去" if chinese else f"Include {name} as well", plan.model_copy(update={"confirmed": [*plan.confirmed, name]})))
    if ranking := found.artifact.get("relationship_ranking"):
        leaders = [ranking[kind][0]["field"] for kind, score in (("numeric", "r"), ("categorical", "eta")) if ranking[kind] and abs(ranking[kind][0][score]) >= .1]
        steps += [(f"画「{name}」和「{plan.value_column}」的图" if chinese else f"Draw {plan.value_column} by {name}",
                   QueryPlan(understanding=asked, task="relationship", group_by=name, value_column=plan.value_column, scope=[*plan.scope, *plan.filters], chart="auto")) for name in leaders]
    elif found.tool == "evaluate_prediction":
        steps.append((f"看哪些列对预测「{plan.value_column}」最重要" if chinese else f"Which columns matter most for predicting {plan.value_column}",
                      plan.model_copy(update={"task": "factors", "asked": "重要性"})))
    artifact = {**found.artifact, "plan_result": {"kind": plan.task, "used": len(after.frame) if after else len(frame)}}
    artifact["analysis_scope"] = {"rows": artifact["plan_result"]["used"], "steps": list(after.steps) if after else []}
    if "feature_importance" in artifact:
        artifact["chart"] = {"plan": plan.model_dump(), "chinese": chinese}
    call = {"name": found.tool, "args": found.parameters, "id": f"plan-{uuid4().hex}"}
    text = f"{found.text}\n\n**{'我的理解：' if chinese else 'My reading:'}** {describe_plan(plan.model_copy(update={'filters': []}) if plan.task == 'prediction' else plan, chinese)}"
    if found.pending:
        names = "、".join(f"「{name}」" for name in found.pending) if chinese else ", ".join(found.pending)
        text += f"{names}像编号，或者像结果本身的副本，先没有算进去。" if chinese else f" {names} looks like a record number or a copy of the result, so it was left out."
    return make_state(plan, attempts, after, [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=found.text, name=found.tool, tool_call_id=call["id"], artifact=artifact),
        AIMessage(content=explain_names(text, frame, chinese), response_metadata={
            "plan_next": [{"label": explain_names(label, frame, chinese), "plan": step.model_dump(), "keep": kept} for label, step in steps]}),
    ], context)


def broken_down(plan: QueryPlan, frame: pd.DataFrame) -> QueryPlan | None:
    """Split a single number by the first column with a few categories."""
    if plan.task != "aggregate" or plan.compute != "none" or plan.group_by:
        return None
    used = {item.column for item in [*plan.scope, *plan.filters] if item.operator == "equals"}
    for name, values in frame.items():
        if name in used or is_number_column(values) or date_values(values) is not None or RECORD_ID.search(name):
            continue
        if 2 <= values.nunique() <= MAX_BREAKDOWN_GROUPS:
            return plan.model_copy(update={"group_by": name, "order": "highest_first"})
    return None


def next_steps(plan: QueryPlan, result: dict | None, frame: pd.DataFrame, other: QueryPlan | None, chinese: bool, kept: bool) -> list[dict]:
    """Offer related calculations that need no typing and no model."""
    steps = []

    def offer(label, changed, keep=False):
        steps.append({"label": explain_names(label, frame, chinese), "plan": changed.model_dump(), "keep": keep})

    if other is not None and other.scope:
        carried = describe_filters(other.scope, chinese)
        offer(f"再限定{carried}" if chinese else f"Also limit to {carried}", other, True)
    elif other is not None:
        dropped = describe_filters(plan.scope, chinese)
        offer(f"不限定{dropped}，再算一次" if chinese else f"Without the condition {dropped}", other)
    if result is None:
        return steps
    repeated = frame.attrs.get("repeated", 0)
    if repeated and not plan.distinct and result["kind"] != "rows" and plan.method != "count_distinct":
        offer(f"去掉重复的 {repeated:,} 行再算" if chinese else f"Leave out {repeated:,} repeated rows", plan.model_copy(update={"distinct": True}), kept)
    if result["kind"] == "table" and plan.limit and result["groups"] > len(result["table"]):
        offer("看完整排名" if chinese else "Show the full ranking", plan.model_copy(update={"limit": None}), kept)
    if result["kind"] == "number" and result["used"] > 1 and (divided := broken_down(plan, frame)):
        offer(f"按「{divided.group_by}」分开看" if chinese else f"Break down by {divided.group_by}", divided, kept)
    if not plan.chart and result["kind"] in {"table", "relationship", "distribution"} and can_draw(plan, result):
        offer("画成图" if chinese else "Draw a chart", plan.model_copy(update={"chart": "auto"}), kept)
    return steps


def ask_back(text: str, question: str, options: list[dict], frame: pd.DataFrame, scope: str = "open") -> AIMessage:
    chinese = is_chinese(question, frame)
    text, options = explain_names(text, frame, chinese), [{**option, "label": explain_names(option["label"], frame, chinese)} for option in options]
    listed = "\n".join(f"{number}. {option['label']}" for number, option in enumerate(options, 1))
    choice = {"question": question, "text": text, "options": options, "scope": scope}
    return AIMessage(content=f"{text}\n\n{listed}" if listed else text, response_metadata={"plan_choice": choice})


def ask_for_scope(question: str, kept: QueryPlan, wide: QueryPlan, frame: pd.DataFrame, chinese: bool) -> AIMessage:
    """Let the user pick the records when a follow-up question does not say whether the earlier conditions still count."""
    options = []
    for plan in (kept, wide):
        rows, conditions = run_plan(plan, frame)["used"], describe_filters(scope_filters(plan), chinese)
        if chinese:
            label = f"只看{conditions}的记录（{rows:,} 条）" if conditions else f"看全部记录（{rows:,} 条）"
        else:
            label = f"Only records where {conditions} ({rows:,} records)" if conditions else f"All records ({rows:,} records)"
        options.append({"label": label, "plan": plan.model_dump(), "keep": plan is kept})
    text = "这个问题要看哪些记录？点一个就行。" if chinese else "Which records should this question cover?"
    return ask_back(text, question, options, frame)


def unexplained_code(question: str, plan: QueryPlan, frame: pd.DataFrame) -> tuple[str, str] | None:
    """Find a code such as status 2 that the plan picked, although neither the question nor the table says what it means."""
    codes = code_columns(frame)
    chosen = [(item.column, item.phrase, item.values) for item in plan.filters if item.operator not in EMPTY_OPERATORS]
    chosen += [(part.column, question, [part.value]) for part in plan.parts]
    for column, phrase, values in chosen:
        stated = re.findall(r"\d+", phrase)
        if column in codes and not all(str(value).split(".")[0] in stated or explained(column, value, phrase, frame) for value in values):
            return column, phrase
    return None


def explained(column: str, value: str, phrase: str, frame: pd.DataFrame) -> bool:
    """Accept a code whose stated meaning fits the words of the question."""
    known = code_labels(frame, column)
    label = known.get(int(value)) if value.isdigit() else None
    if label is None:
        return False
    return len(known) == len(code_columns(frame)[column]) or bool(set(label.casefold()) & set(phrase.casefold()) - set("已未的不 "))


def ask_for_code(question: str, plan: QueryPlan, unexplained: tuple[str, str], frame: pd.DataFrame, chinese: bool, scope: str) -> AIMessage:
    """Let the user say which code is meant, and show how many records each one has."""
    column, phrase = unexplained
    phrase = re.sub(r"的(?:订单|记录)?$", "", phrase) or phrase
    counts = frame[column].value_counts()
    options = []
    known = code_labels(frame, column)
    # A code that already has a meaning is not the answer, unless every code has one.
    unknown = [code for code in code_columns(frame)[column] if code not in known]
    for code in (unknown or code_columns(frame)[column])[:MAX_CODE_OPTIONS]:
        filters = [item if item.column != column else Filter(phrase=item.phrase, column=column, operator="equals", values=[str(code)]) for item in plan.filters]
        chosen = plan.model_copy(deep=True, update={"filters": filters, "parts": [part for part in plan.parts if part.column != column]})
        if plan.parts:
            chosen.filters.append(Filter(phrase=phrase, column=column, operator="equals", values=[str(code)]))
        meaning = "" if code not in known else f"（{known[code]}）" if chinese else f" ({known[code]})"
        label = f"「{column}」是 {code}{meaning} 的（{counts[code]:,} 条）" if chinese else f"{column} is {code}{meaning} ({counts[code]:,} records)"
        option = {"label": label, "answer": str(code), "plan": chosen.model_dump()}
        if len(name := re.sub(r"的.*$|(?:订单|记录)$", "", phrase)) <= MAX_CODE_NAME:
            option["learn"] = [column, code, name]
        options.append(option)
    text = (f"「{column}」里只有数字代码，表里没有说明各代表什么。你说的“{phrase}”是哪一个？" if chinese
            else f"{column} holds only number codes, and the table does not explain them. Which one do you mean by \"{phrase}\"?")
    return ask_back(text, question, options, frame, scope)


def ask_for_column(question: str, plan: QueryPlan, frame: pd.DataFrame, chinese: bool, scope: str) -> AIMessage:
    """Name what the table lacks, and offer the numeric columns when one of them could replace it in the question."""
    missing = ("、" if chinese else ", ").join(plan.unclear)
    # Only a missing measure, such as profit, can be replaced by another number. A missing group, such as men, cannot.
    codes = code_columns(frame)
    states = [name for name in codes if STATUS_NAME.search(f"{name} {meaning_of(frame, name, True)} {meaning_of(frame, name, False)}")]
    if len(plan.unclear) == 1 and len(states) == 1 and not plan.group_by:
        if RATE.fullmatch(missing):
            return ask_for_rate(question, missing, states[0], codes[states[0]], frame, chinese, scope)
        if STATE_WORD.search(missing) and COUNTING.search(question):
            # A state such as 已完成 can only be one of the codes.
            count = QueryPlan(understanding=plan.understanding, subject=missing, task="aggregate", method="count",
                              filters=[Filter(phrase=missing, column=states[0], operator="equals", values=[str(codes[states[0]][0])])])
            return ask_for_code(question, count, (states[0], missing), frame, chinese, scope)
    replaceable = len(plan.unclear) == 1 and MONEY.search(missing) and plan.unclear[0] in question and (plan.unclear[0] in plan.subject or plan.subject in plan.unclear[0])
    columns = [name for name, values in frame.items() if is_number_column(values) and name not in codes and MONEY.search(f"{name} {meaning_of(frame, name, True)} {meaning_of(frame, name, False)}")] if replaceable else []
    options = [{"label": f"改用「{name}」" if chinese else f"Use {name} instead", "answer": name, "replace": [[plan.unclear[0], name]]}
               for name in columns[:MAX_OPTIONS]]
    if options:
        text = (f"表里没有记录「{missing}」。要改用下面哪一列？都不合适的话，这个问题就算不了。" if chinese
                else f"The table does not record {missing}. Should I use one of these columns? If none fits, I cannot calculate this.")
    else:
        names = ("、".join(f"「{name}」" for name in frame.columns) if chinese else ", ".join(map(str, frame.columns)))
        text = (f"表里没有记录「{missing}」，所以这个问题算不了。现有的列是：{names}。" if chinese
                else f"The table does not record {missing}, so I cannot calculate this. Its columns are: {names}.")
    return ask_back(text, question, options, frame, scope)


def ask_for_rate(question: str, rate: str, column: str, codes: list[int], frame: pd.DataFrame, chinese: bool, scope: str) -> AIMessage:
    """A rate that no column holds may still be the share of one status code."""
    known, options = code_labels(frame, column), []
    for code in codes[:MAX_CODE_OPTIONS]:
        plan = QueryPlan(subject=rate, understanding=question, task="aggregate", method="count", compute="share", parts=[Part(column=column, value=str(code))])
        name = f"{code}（{known[code]}）" if code in known else str(code)
        options.append({"label": f"算「{column}」是 {name} 的占比" if chinese else f"Share of records where {column} is {name}", "answer": str(code), "plan": plan.model_dump()})
    text = (f"表里没有现成的「{rate}」。不过「{column}」是数字代码，如果其中一个就代表这种情况，点它就能算出占比：" if chinese
            else f"The table has no {rate} column. {column} holds number codes, so if one of them stands for this, pick it to get its share:")
    return ask_back(text, question, options, frame, scope)


def share_readings(question: str, plan: QueryPlan) -> list[QueryPlan]:
    """Read "成都给5分的占多少" both as a share of 成都 and as a share of everyone, unless the question or the plan settles it."""
    labels = share_labels(plan) if plan.compute == "share" and not plan.group_by else []
    if not labels or SHARE_OF_ALL.search(question) or SHARE_WITHIN.search(question):
        return []
    asked = squeeze(question)
    part = max(labels, key=lambda item: asked.find(squeeze(item.phrase)))
    if plan.parts and part.column == plan.parts[0].column:
        return []
    return [share_within(plan, labels, part), plan.model_copy(update={"filters": [*(item for item in plan.filters if item.operator != "equals"), *labels], "parts": []})]


def simpler_plan(plan: QueryPlan, question: str) -> QueryPlan:
    """Leave out filters whose words are not in the question, and a comparison that has nothing to compare."""
    asked = squeeze(question)
    filters = [item for item in plan.filters if (item.values or item.operator in EMPTY_OPERATORS) and squeeze(item.phrase) in asked]
    changes = {"filters": filters}
    if plan.compute == "difference" and len(plan.parts) != 2 and (plan.parts or not plan.group_by):
        changes.update(compute="none", parts=[])
    return plan.model_copy(update=changes)


def ask_for_reading(question: str, candidates: list[QueryPlan], frame: pd.DataFrame, chinese: bool, scope: str) -> AIMessage:
    """Offer the readings that can be calculated, instead of guessing which one is meant."""
    options = {}
    crossed = [plan for plan in candidates if plan.compute == "share" and len({part.column for part in plan.parts}) > 1]
    # Two labels of different columns: either one may be the whole that the share is taken of.
    candidates = [*candidates, *(plan.model_copy(update={"parts": [part], "filters": [*plan.filters, *(
        Filter(phrase=other.value, column=other.column, operator="equals", values=[other.value]) for other in plan.parts if other is not part)]})
        for plan in crossed[-1:] for part in plan.parts)]
    candidates = [plan for plan in candidates if plan not in crossed]
    if crossed:
        both = crossed[-1]  # Or both labels together are the part, and all records the whole.
        candidates.insert(0, both.model_copy(update={"parts": [], "filters": [*both.filters, *(
            Filter(phrase=part.value, column=part.column, operator="equals", values=[part.value]) for part in both.parts)]}))
    # The last attempt is usually the best one. Each is also offered without the parts that the question does not support.
    for plan in [variant for plan in reversed(candidates) for variant in ((simpler_plan(plan, question),) if crossed else (simpler_plan(plan, question), plan))]:
        incomplete = plan.compute == "difference" and len(plan.parts) != 2 and not plan.group_by or (
            plan.compute == "share" and not (plan.parts or plan.group_by or plan.filters))
        shares = plan.compute == "share" and not SHARE_WORDS.search(question)  # A share that nobody asked for only confuses.
        if plan.task in {"aggregate", "list_rows"} and not plan.unclear and not incomplete and not shares:
            try:
                run_plan(plan, frame)
                label = describe_plan(plan, chinese)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                continue
            options.setdefault(label, {"label": label, "plan": plan.model_dump()})
    if options:
        text = "我不确定有没有理解对，先不给数字。你是指：" if chinese else "I am not sure that I understood, so I am not giving a number yet. Do you mean:"
    else:
        text = ("我没能确定这个问题要怎么算，所以先不给数字。请补充要看哪一列，算总和还是平均值，以及只看哪些记录。" if chinese
                else "I could not settle how to calculate this, so I am not giving a number yet. "
                     "Please name the column, whether you want a total or an average, and which records count.")
    return ask_back(text, question, list(options.values())[:MAX_OPTIONS], frame, scope)


def resume_choice(messages, prepared: PreparedDataset | None, dataset: pd.DataFrame, model) -> dict | None:
    """Continue once the user has picked an option or added what was missing."""
    earlier = messages[-2] if len(messages) > 1 else None
    if not isinstance(earlier, AIMessage):
        return None
    frame = prepared.frame if prepared is not None else dataset
    reply = messages[-1].text.strip().rstrip("。.!！").strip()
    if step := next((step for step in earlier.response_metadata.get("plan_next", []) if reply == step["label"]), None):
        if "work" in step:
            return change_table([step["work"]], prepared, dataset, is_chinese(step["label"], frame))
        return chosen_answer(step, prepared, frame, is_chinese(step["label"], frame))
    pending = earlier.response_metadata.get("plan_choice")
    if not pending:
        return None
    question, options = pending["question"], pending["options"]
    chosen = next((option for option in options if reply in {option["label"].rstrip("。."), option.get("answer")}), None)
    if chosen is None and (number := re.fullmatch(r"(?:选|第|option )?\s*(\d)\s*(?:个|项|种)?", reply, re.I)) and 1 <= int(number[1]) <= len(options):
        chosen = options[int(number[1]) - 1]
    if chosen is None and len(options) == 1 and re.fullmatch(r"是|是的|对|对的|嗯|没错|yes|yeah|right|correct", reply, re.I):
        chosen = options[0]
    if chosen is None and options and "keep" in options[0]:
        chosen = next((option for option in options if (names_scope(reply, option) if option["keep"] else WIDE_REPLY.fullmatch(reply))), None)
    if chosen and "work" in chosen:
        return change_table([chosen["work"]], prepared, dataset, is_chinese(question, frame))
    if chosen and "keep" in chosen:
        return chosen_answer(chosen, prepared, frame, is_chinese(question, frame))
    reading = Reading(question, previous_context(messages[:-1]), pending["scope"], chart=pending.get("chart", ""))
    if chosen and "learn" in chosen:
        learn_code(dataset, *chosen["learn"])
        frame.attrs["meanings"] = dataset.attrs["meanings"]
    if chosen and "plan" in chosen:
        return finish_plan(question, QueryPlan(**chosen["plan"]), [{"plan": chosen["plan"], "problems": []}], reading, prepared, frame)
    if chosen:
        for old, new in chosen["replace"]:
            question = question.replace(old, new)
        return answer_with_plan(question, prepared, dataset, model, reading=replace(reading, text=question))
    if options and "keep" in options[0]:
        return None  # The question itself was clear, so another sentence does not complete it.
    if ADVICE.fullmatch(reply) or ABILITIES.fullmatch(reply) or asks_overview(reply):
        return None
    if len(reply) <= 30 and not SMALL_TALK.match(reply) and not NEW_QUESTION.search(messages[-1].text) and not (read_chart(reply)[1] or PREDICT.search(reply) or EACH_GROUP.search(reply)):
        text = f"{question}（{reply}）" if is_chinese(question, frame) else f"{question} ({reply})"
        return answer_with_plan(question, prepared, dataset, model, reading=replace(reading, text=text))
    return None


def names_scope(reply: str, option: dict) -> bool:
    """Accept a typed answer such as "只看中国" or "沿用刚才的"."""
    values = [value for item in option["plan"]["scope"] for value in item["values"]]
    named = "|".join(re.escape(value) for value in values)
    return bool(KEEP_REPLY.search(reply) or named and re.fullmatch(rf"(?:只看|只算|只要|看|算|only|just)?\s*(?:{named})\s*(?:的|人|地区|区|就行)*", reply, re.I))


def chosen_answer(option: dict, prepared, frame: pd.DataFrame, chinese: bool) -> dict:
    plan = QueryPlan(**option["plan"])
    return calculated_answer(plan, [{"plan": option["plan"], "problems": []}], prepared, frame, chinese, kept=option["keep"], other=without_scope(plan))


def condition_evidence(plan: QueryPlan, chinese: bool) -> list[str]:
    """Pair each condition with the words of the question that it comes from."""
    carried = [f"沿用前面的条件 → {describe_filters([item], True)}" if chinese else f"From the earlier question → {describe_filters([item], False)}"
               for item in plan.scope]
    if not plan.filters:
        return carried or ["问题里没有识别到筛选条件，所以用了全部记录。" if chinese else "No condition was found in the question, so all records count."]
    return carried + [f"原话“{item.phrase}” → {describe_filters([item], True)}" if chinese else f'"{item.phrase}" → {describe_filters([item], False)}'
            for item in plan.filters]
