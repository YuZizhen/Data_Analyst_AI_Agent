"""Recognize requests to clean, restore or extend the table, and carry them out without a model."""

import re

import pandas as pd

from src.column_meanings import meaning_of, plain_meaning
from src.tools.dataset import AnalysisError, PreparedDataset
from src.tools.formulas import formula_values
from src.tools.preprocessing import apply_step, missing_mask

POLITE = r"(?:请|帮我|麻烦你?|先|你|把|将|给我|可以|能不能|\s)*"
ENDING = r"(?:一下|吧|了|掉|好吗|可以吗|吗|\s)*"
REMOVE = r"(?:删除|删掉|删去|删了|去掉|去除|清除|清掉|剔除|排除|移除|清理|扔掉|不要)"
EMPTY = r"(?:缺失值?|空值|空白值?|为空|空着|没有?填写?|缺)"
THINGS = r"(?:的|行|记录|数据|订单|条|值|那些|部分)*"
ALL = r"(?:所有|全部|完全|这些|那些|表里|表格里?|数据里?|里面|中|的|有)*"
DEDUPE = re.compile(
    rf"{POLITE}(?:数据|表格?|这张表)?(?:按(?P<columns>.+?))?(?:进行|做)?去(?:个)?重{ENDING}|{POLITE}{ALL}{REMOVE}{ALL}(?:重复|一模一样|一样){THINGS}{ENDING}|{POLITE}{ALL}(?:重复|一模一样|一样){THINGS}(?:都|全部)?{REMOVE}{ENDING}"
    r"|(?:please )?(?:remove|drop|delete)(?: the| all| any)* (?:duplicates?|duplicated?|repeated)(?: rows| records)?|(?:please )?deduplicate(?: the)?(?: table| data| rows)?", re.I)
DROP_EMPTY = re.compile(
    rf"{POLITE}{REMOVE}{ALL}(?P<first>[^，,。]*?)(?:列|这一列|字段)?(?:里|中)?(?:的|是|有|都)*{EMPTY}{THINGS}{ENDING}|{POLITE}(?P<second>[^，,。]*?)(?:列|字段)?(?:里|中)?(?:的|是|有)*{EMPTY}{THINGS}(?:都|全部)?{REMOVE}{ENDING}"
    rf"|{POLITE}{REMOVE}{ALL}(?:没有?填写?|缺少|缺失?|没有)(?:了)?(?P<fifth>[^，,。]+?)(?:的(?:行|记录|数据|订单|条|人|那些|部分)*|(?:行|记录|数据)){ENDING}"
    r"|(?:please )?(?:remove|drop|delete)(?: the| all| any)*(?: rows| records)? (?:where|with|that have)? ?(?:missing|empty|blank|null)(?: values?)?(?: (?:in|for|of) (?P<third>.+?))?"
    r"|(?:please )?(?:remove|drop|delete)(?: the| all| any)* (?:rows|records) (?:where|with)(?: a| an)? (?P<fourth>.+?) (?:is |are )?(?:missing|empty|blank|null)", re.I)
RESTORE = re.compile(
    rf"{POLITE}(?:恢复|还原|回到|用回)(?:成|到|为)?(?:原始|原来|最初|一开始|原)?(?:的)?(?:数据|表格?|样子|状态|全表)?{ENDING}|{POLITE}(?:撤销|取消)(?:所有|全部|刚才的?|之前的?)*(?:清洗|清理|整理|修改|改动|筛选|去重){ENDING}"
    r"|(?:please )?(?:reset|restore|undo)(?: the| all| my)*(?: original)?(?: data(?:set)?| table| rows| changes| cleaning)?", re.I)
CONVERT = re.compile(
    rf"{POLITE}(?P<column>.+?)(?:这?一?列|字段)?(?:转|转换|改|变|换)(?:成|为)(?P<type>数字|数值|日期|时间|文本|文字|字符串)(?:格式|类型|型)?{ENDING}"
    r"|(?:please )?convert (?P<english>.+?) (?:in)?to (?:a )?(?P<kind>number|date|text)s?", re.I)
FILL = re.compile(rf"{EMPTY}.{{0,8}}(?:填充|填上|填成|填为|补上|补全|补成|当成|当作|换成|改成)|(?:填充|填上|补上|补全|填补).{{0,8}}{EMPTY}|\b(?:fill|impute|replace)\b.{{0,20}}\b(?:missing|empty|blank|null)\b", re.I)
REPEATED = re.compile(
    r"(?:这张表|这份数据|数据|表)?(?:里|中)?(?:面)?(?:有没有|有多少|有几|有|多少|几|是否有|存在)(?:行|条|个)*(?:完全)?(?:的)?重复(?:的)?(?:行|记录|数据|订单|值)*(?:吗|有多少(?:行|条)?)?"
    r"|重复(?:的)?(?:行|记录|数据|订单)*(?:有)?(?:多少|几)(?:行|条|个)?|(?:how many|are there(?: any)?|any) (?:duplicates?|duplicated?|repeated)(?: rows| records)?(?: are there)?", re.I)
NEXT_CLAUSE = re.compile(r"[,，。;；]\s*(?:然后|再|接着|之后|并且?)?|(?:之后|以后|后)?(?:然后|接着|再)(?=.)|\s+(?:and then|then|and)\s+", re.I)
FORMULA = re.compile(r"[（(，,]?\s*(?:其中|where|令|设)?\s*(?P<name>[A-Za-z_\u3400-\u9fff][\w]*)\s*=\s*(?P<formula>[\w\s.+*/()×÷−-]+?)\s*[)）]?\s*[?？。.!！]?\s*$")
ADDS_COLUMN = re.compile(r"[\s,，:：]*(?:请|帮我|给我|再)*(?:新增|增加|添加|新建|加上?|算出?)?(?:一个|一)?(?:新)?(?:列|字段)?(?:叫|名为|名叫)?[\s,，:：]*|(?:please )?(?:add|create)(?: an?| the)?(?: new)?(?: column)?(?: called| named)?\s*", re.I)
KINDS = {"数字": "number", "数值": "number", "日期": "date", "时间": "date", "文本": "text", "文字": "text", "字符串": "text"}


def find_column(text: str, frame: pd.DataFrame) -> str | None:
    """Match a name or its meaning, ignoring case, spaces and underscores."""
    def plain(name):
        return re.sub(r"[\s_「」\"'`-]+", "", str(name)).casefold()

    wanted = plain(re.sub(r"^(?:the )|(?:列|字段| column| field)$", "", text.strip(), flags=re.I))
    if not wanted:
        return None
    for names in ([(name, name) for name in frame], [(plain_meaning(meaning_of(frame, name, language)), name) for name in frame for language in (True, False)]):
        if found := next((name for label, name in names if label and plain(label) == wanted), None):
            return found
    return None


def find_columns(text: str, frame: pd.DataFrame) -> list[str] | None:
    """Return the named columns, or None when a word is no column."""
    if single := find_column(text, frame):
        return [single]
    found = [find_column(part, frame) for part in re.split(r"[、,，和或与及]|\band\b|\bor\b", text) if part.strip()]
    return found if found and all(found) else None


def read_command(text: str, frame: pd.DataFrame) -> dict | None:
    """Read one request as a step, a restore, or a question about which column is meant."""
    text = text.strip().rstrip("。.!！?？ ")
    if RESTORE.fullmatch(text):
        return {"restore": True}
    if match := DEDUPE.fullmatch(text):
        columns = find_columns(match["columns"], frame) if match["columns"] else None
        return None if match["columns"] and columns is None else {"tool": "drop_duplicates", "parameters": {"columns": columns}}
    if match := DROP_EMPTY.fullmatch(text):
        named = next((part for part in match.groupdict().values() if part and part.strip()), "")
        if not named:
            return {"choose_empty": True}
        columns = find_columns(named, frame)
        return {"tool": "drop_missing", "parameters": {"columns": columns}} if columns else None
    if match := CONVERT.fullmatch(text):
        column = find_column(match["column"] or match["english"], frame)
        kind = KINDS.get(match["type"]) or (match["kind"] or "").casefold()
        return {"tool": "convert_column", "parameters": {"column_name": column, "data_type": kind, "date_format": None}} if column else None
    if FILL.search(text) and len(text) <= 30:
        return {"fill": True}
    return None


def split_commands(question: str, frame: pd.DataFrame) -> tuple[list[dict], str]:
    """Return the leading requests to change the table, and the question that remains."""
    commands, rest = [], question.strip()
    while rest:
        if command := read_command(rest, frame):
            return [*commands, command], ""
        found = next(((command, rest[mark.end():]) for mark in NEXT_CLAUSE.finditer(rest) if (command := read_command(rest[:mark.start()], frame))), None)
        if found is None:
            break
        commands.append(found[0])
        rest = found[1].strip()
    return commands, rest


def split_formula(question: str, frame: pd.DataFrame) -> tuple[dict | None, str]:
    """Read "revenue = units × price" at the end of a question as a new column."""
    match = FORMULA.search(question)
    if not match or find_column(match["name"], frame) or not re.search(r"[+*/×÷−-]", match["formula"]):
        return None, question
    # People write 金额 where the column is called amt.
    formula = re.sub(r"[^\W\d]\w*", lambda word: find_column(word[0], frame) or word[0], match["formula"].strip())
    try:
        formula_values(frame, formula)
    except AnalysisError:
        return None, question
    return {"tool": "add_column", "parameters": {"column_name": match["name"], "expression": formula}}, "" if ADDS_COLUMN.fullmatch(question[:match.start()]) else question[:match.start()].strip()


def run_command(command: dict, prepared: PreparedDataset | None, dataset: pd.DataFrame) -> PreparedDataset:
    return apply_step(prepared, dataset, command["tool"], command["parameters"])


def describe_step(step: dict, chinese: bool) -> str:
    params, removed = step["parameters"], step["rows_before"] - step["rows_after"]
    names = [f"「{name}」" if chinese else name for name in params.get("columns") or []]
    left = f"剩下 **{step['rows_after']:,}** 条" if chinese else f"**{step['rows_after']:,}** records remain"
    if step["tool"] == "drop_duplicates":
        if chinese:
            same = f"「{'、'.join(params['columns'])}」相同" if params["columns"] else "完全一样"
            return f"去掉了 **{removed:,}** 条{same}的重复记录，每组留第一条，{left}。" if removed else f"没有{same}的重复记录，表没有变化。"
        return f"Removed **{removed:,}** repeated records and kept the first of each. {left}." if removed else "There are no repeated records, so nothing changed."
    if step["tool"] == "drop_missing":
        return f"去掉了 **{removed:,}** 条没有填{'或'.join(names)}的记录，{left}。" if chinese else f"Removed **{removed:,}** records without {' or '.join(names)}. {left}."
    if step["tool"] == "add_column":
        return f"加了一列「{params['column_name']}」，等于 {params['expression']}。" if chinese else f"Added the column {params['column_name']}, which is {params['expression']}."
    kind = {"number": "数字", "date": "日期", "text": "文字"}[params["data_type"]] if chinese else params["data_type"]
    return f"「{params['column_name']}」已按{kind}来读。" if chinese else f"{params['column_name']} is now read as a {kind}."


def empty_columns(frame: pd.DataFrame) -> dict[str, int]:
    return {name: count for name in frame if (count := int(missing_mask(frame[name]).sum()))}
