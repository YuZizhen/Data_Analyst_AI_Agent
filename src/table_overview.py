"""Describe a table without the model: what each column holds, what is missing, and what to be careful about."""

import re

import pandas as pd

from src.column_meanings import code_labels, explain_names, meaning_of, plain_meaning
from src.query_plan import RECORD_ID, QueryPlan, code_columns, is_number_column
from src.tools.dataset import date_values, finite_numbers
from src.tools.preprocessing import missing_mask

MAX_COLUMNS = 40
MAX_LABELS = 4
MAX_GROUPS = 12
THING = r"(?:表格?|数据集?|文件|csv|table|data(?:set)?|file)"
OVERVIEW = re.compile(
    rf"(?:介绍|概括|总结|描述|讲讲|说说|看看|看一?下|了解)(?:一下)?(?:一下|这|那|份|个|张|我的|整个|的|\s)*{THING}(?:的?(?:情况|内容|概况|结构))?(?:吧|呗|吗)?"
    rf"|(?:这|那)?(?:份|个|张)?(?:的|\s)*{THING}(?:里|中)?(?:面)?(?:都|主要)?(?:的?(?:概况|概览|质量|情况)(?:怎么样|如何)?|(?:是|在)?(?:讲|关于|说|记录)(?:了|的)?(?:是)?(?:什么|啥)(?:的)?|(?:是)?(?:什么|啥)(?:表|数据)?"
    r"|有(?:什么|啥|哪些)(?:问题|内容|信息|毛病|字段|列|东西)?|干净吗|靠谱吗|(?:能|可以|适合)(?:分析|问|看|做)(?:些)?(?:什么|啥|哪些(?:东西|问题)?))(?:吗|呢)?"
    r"|(?:这|那)?(?:份|个|张)?(?:数据|表格?)?(?:里|中)?(?:的|有)?(?:多少|没有)?(?:缺失值?|空值|空白)(?:的)?(?:情况)?(?:怎么样|如何|多吗|严重吗|多不多|有多少|吗)?|(?:有)?(?:哪些|哪几个|哪个|哪几?|哪一|什么)(?:列|字段)(?:有|的)?(?:缺失|缺|空|没填)(?:值|的)?(?:得)?(?:最多|比较多|多)?"
    rf"|(?:please )?(?:describe|summari[sz]e|explain|introduce)(?: me)? (?:this|the|my) {THING}|(?:give me )?an? overview(?: of (?:this|the|my) {THING})?"
    rf"|(?:tell me|what is|what's|whats) (?:about |in |this |the |my )+{THING}(?: about)?|(?:is|are) (?:this|the|my) {THING} clean|(?:any|what) (?:problems|issues) (?:with|in|are in) (?:this|the|my) {THING}"
    r"|what columns (?:are there|are in (?:this|the|my) (?:table|data|file)|does (?:this|the|my) (?:table|data|file) have)|what can (?:i|you) (?:ask|analy[sz]e)(?: about (?:this|the|my) (?:table|data|file))?"
    r"|(?:how many|any|which columns have|are there(?: any)?|where are the) (?:missing|empty|blank) values(?: are there)?(?: in (?:this|the|my) (?:table|data|file))?",
    re.I,
)


def asks_overview(question: str) -> bool:
    return bool(OVERVIEW.fullmatch(re.sub(r"^(?:请|帮我|麻烦|先|你|能不能|可以|给我|\s)+|[\s?？。.!！]+$", "", question)))


def column_content(frame: pd.DataFrame, name: str, codes: dict, chinese: bool) -> str:
    values = frame[name]
    if missing_mask(values).all():
        return "全是空的" if chinese else "empty"
    if (dates := date_values(values)) is not None:
        return f"日期，{dates.min():%Y-%m-%d} 到 {dates.max():%Y-%m-%d}" if chinese else f"dates, {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}"
    if name in codes:
        known = code_labels(frame, name)
        shown = ("、" if chinese else ", ").join(f"{code}={known[code]}" if code in known else str(code) for code in codes[name])
        return f"数字代码 {shown}" if chinese else f"number codes {shown}"
    if is_number_column(values) and not RECORD_ID.search(name):
        numbers = finite_numbers(values)
        return f"数字，{numbers.min():,.10g} 到 {numbers.max():,.10g}" if chinese else f"numbers, {numbers.min():,.10g} to {numbers.max():,.10g}"
    labels = values[~missing_mask(values)].astype("string").str.strip().value_counts()
    if len(labels) > MAX_GROUPS:
        example = str(labels.index[0])[:20]
        return f"{len(labels):,} 种不同的值，例如 {example}" if chinese else f"{len(labels):,} different values, such as {example}"
    shown = ("、" if chinese else ", ").join(str(label)[:20] for label in labels.index[:MAX_LABELS])
    more = len(labels) - MAX_LABELS
    return shown + ((f" 等 {len(labels)} 种" if chinese else f" and {more} more") if more > 0 else "")


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def describe_overview(frame: pd.DataFrame, chinese: bool) -> str:
    codes, rows = code_columns(frame), len(frame)
    header = "| 列 | 意思 | 内容 | 空缺 |" if chinese else "| Column | Meaning | Content | Empty |"
    lines, gaps = [header, "|---|---|---|---|"], {}
    for name in frame.columns[:MAX_COLUMNS]:
        if missing := int(missing_mask(frame[name]).sum()):
            gaps[name] = missing
        empty = f"{missing:,}（{missing / rows:.1%}）" if chinese else f"{missing:,} ({missing / rows:.1%})"
        lines.append(f"| {cell(str(name))} | {cell(plain_meaning(meaning_of(frame, name, chinese)))} | {cell(column_content(frame, name, codes, chinese))} | {empty if missing else ''} |")
    if hidden := len(frame.columns) - MAX_COLUMNS:
        if hidden > 0:
            lines.append(f"\n还有 {hidden} 列没有列出来。" if chinese else f"\n{hidden} more columns are not listed.")
    opening = f"这张表有 **{rows:,}** 行、**{len(frame.columns)}** 列。" if chinese else f"This table has **{rows:,}** rows and **{len(frame.columns)}** columns."
    if gaps:
        worst = max(gaps, key=gaps.get)
        opening += (f"有 {len(gaps)} 列存在空缺，最多的是「{worst}」，缺 {gaps[worst]:,} 条（{gaps[worst] / rows:.1%}）。" if chinese
                    else f" {len(gaps)} columns have gaps. The largest is {worst}, empty in {gaps[worst]:,} rows ({gaps[worst] / rows:.1%}).")
    else:
        opening += "没有空缺。" if chinese else " Nothing is missing."
    careful = []
    if repeated := frame.attrs.get("repeated", 0):
        careful.append(f"有 {repeated:,} 行和别的行完全一样，可能是重复导出。默认会算进去，每次回答下面可以点“去掉重复”再算。" if chinese
                       else f"{repeated:,} rows are exact copies of others. They count unless you choose to leave them out below an answer.")
    for name in codes:
        if unknown := [code for code in codes[name] if code not in code_labels(frame, name)]:
            shown = ("、" if chinese else ", ").join(map(str, unknown))
            careful.append(f"「{name}」里的 {shown} 代表什么，表里没有说明。用到时我会先问你，也可以在左边“查看字段”里写上，例如“状态，0=已取消，1=已完成”。" if chinese
                           else f"The table does not explain {shown} in {name}. I will ask when it matters.")
    for name, missing in gaps.items():
        if date_values(frame[name]) is not None:
            careful.append(f"「{name}」是日期，空着可能只是还没发生。" if chinese else f"{name} is a date, so an empty one may just mean that it has not happened yet.")
        elif missing >= .3 * rows:
            careful.append(f"「{name}」缺了三成以上，用它算出来的平均值只代表填了的那部分。" if chinese else f"{name} is empty in many rows, so its average describes only the rest.")
    notes = [note for note in frame.attrs.get("notes", ()) if "一样" not in note and "重复" not in note] if chinese else []
    opening, careful, notes = explain_names(opening, frame, chinese), *([explain_names(item, frame, chinese) for item in items] for items in (careful, notes))
    text = f"{opening}\n\n" + "\n".join(lines)
    if careful:
        text += f"\n\n**{'要留意：' if chinese else 'Be careful:'}**\n" + "\n".join(f"- {item}" for item in careful)
    if notes:
        text += "\n\n**读表时已经整理过：**\n" + "\n".join(f"- {note}" for note in notes)
    return text


def first_questions(frame: pd.DataFrame) -> list[QueryPlan]:
    """Suggest up to three calculations that suit the columns of this table."""
    codes = code_columns(frame)
    names = [name for name in frame.columns[:MAX_COLUMNS] if not RECORD_ID.search(f"{name} {meaning_of(frame, name, True)}")]
    dates = [name for name in names if date_values(frame[name]) is not None]
    numbers = [name for name in names if name not in codes and name not in dates and is_number_column(frame[name])]
    groups = [name for name in names if name not in codes and name not in dates and name not in numbers and 2 <= frame[name].nunique() <= min(MAX_GROUPS, len(frame) / 2)]
    plans = []
    if numbers:
        # Prices and amounts vary more than scores and quantities, so they are the likelier subject.
        measure = max(numbers, key=lambda name: finite_numbers(frame[name]).nunique())
        plans += [QueryPlan(understanding="", task="aggregate", method="mean", value_column=measure, group_by=group, order="highest_first") for group in groups[:1]]
    plans += [QueryPlan(understanding="", task="aggregate", method="count", group_by=group, order="highest_first") for group in groups[-1:]]
    plans += [QueryPlan(understanding="", task="aggregate", method="count", group_by=date, time_grain="month") for date in dates[:1]]
    return plans
