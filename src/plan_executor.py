"""Calculate a checked query plan with pandas, and word the result without the model."""

import re

import pandas as pd
from langchain_core.tools import ToolException

from src.query_plan import Filter, QueryPlan, date_values
from src.tools.dataset import finite_numbers
from src.tools.preprocessing import filter_frame

PERIOD_CODES = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}
CHINESE = {
    "sum": "总和", "mean": "平均值", "median": "中位数", "min": "最小值", "max": "最大值", "std": "标准差",
    "equals": "是", "not_equals": "不是", "in": "是", "not_in": "不是", "greater_than": "大于", "at_least": "不低于",
    "less_than": "小于", "at_most": "不高于", "in_period": "在", "day": "日", "week": "周", "month": "月", "quarter": "季度", "year": "年",
}
ENGLISH = {
    "sum": "total", "mean": "average", "std": "standard deviation", "min": "minimum", "max": "maximum",
    "equals": "is", "not_equals": "is not", "in": "is", "not_in": "is not", "greater_than": "is above", "at_least": "is at least",
    "less_than": "is below", "at_most": "is at most", "in_period": "is in",
}


def select_rows(frame: pd.DataFrame, item: Filter) -> pd.DataFrame:
    dates = date_values(frame[item.column])
    if item.operator == "in_period":
        periods = [pd.Period(value.replace("-Q", "Q")) for value in item.values]
        return frame[sum((dates.between(period.start_time, period.end_time) for period in periods), pd.Series(False, index=frame.index)) > 0]
    if item.operator == "not_in":
        for value in item.values:
            frame = filter_frame(frame, item.column, "not_equals", value)
        return frame
    if dates is not None:
        kept = filter_frame(frame.assign(**{item.column: dates}), item.column, item.operator, item.values if item.operator == "in" else item.values[0])
        return frame.loc[kept.index]
    return filter_frame(frame, item.column, item.operator, item.values if item.operator == "in" else item.values[0])


def select_all(frame: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    for item in filters:
        frame = select_rows(frame, item)
    return frame


def share_filters(plan: QueryPlan) -> tuple[list[Filter], list[Filter]]:
    """Split the filters of a share without parts into those of the whole and those of the part.

    A number range is the part before a period is, and a period before a label: the share of scores above 90 in class one
    is a share of class one.
    """
    if plan.compute != "share" or plan.parts or plan.group_by:
        return plan.filters, []
    for operators in ({"greater_than", "at_least", "less_than", "at_most"}, {"in_period"}):
        if part := [item for item in plan.filters if item.operator in operators]:
            return [item for item in plan.filters if item not in part], part
    return [], plan.filters


def measure(frame: pd.DataFrame, plan: QueryPlan) -> float:
    if plan.method == "count":
        return float(len(frame))
    values = finite_numbers(frame[plan.value_column]).dropna()
    if values.empty:
        raise ToolException("No rows match these conditions.")
    return float(getattr(values, plan.method)())


def grouped_measure(frame: pd.DataFrame, plan: QueryPlan) -> pd.DataFrame:
    if plan.time_grain != "none":
        groups = date_values(frame[plan.group_by]).dt.to_period(PERIOD_CODES[plan.time_grain]).astype("string")
    else:
        groups = frame[plan.group_by].astype("string").str.strip()
    if plan.method == "count":
        sizes = groups.groupby(groups).size()
        return pd.DataFrame({"value": sizes.astype(float), "rows": sizes})
    values = finite_numbers(frame[plan.value_column])
    table = pd.DataFrame({"value": values.groupby(groups).agg(plan.method), "rows": values.groupby(groups).count()})
    return table.dropna(subset="value").astype({"value": float})


def run_plan(plan: QueryPlan, frame: pd.DataFrame) -> dict:
    """Return a number, a table of groups, or the selected records."""
    if plan.task not in {"aggregate", "list_rows"}:
        return {"kind": plan.task}
    whole, part_filters = share_filters(plan)
    frame = select_all(frame, whole)
    if plan.task == "list_rows":
        if plan.order != "none":
            order = finite_numbers(frame[plan.value_column]).dropna().sort_values(ascending=plan.order == "lowest_first", kind="stable")
            frame = frame.loc[order.index]
        return {"kind": "rows", "rows": frame.head(plan.limit or 10).to_dict(orient="records"), "used": len(frame)}
    result = {"used": len(frame)}
    if plan.compute == "difference" and plan.parts:
        first, second = (measure(filter_frame(frame, part.column, "equals", part.value), plan) for part in plan.parts)
        return {**result, "kind": "number", "value": first - second, "parts": [first, second]}
    if plan.compute == "share" and not plan.group_by:
        total = measure(frame, plan)
        chosen = [select_all(frame, part_filters)] if part_filters else [filter_frame(frame, item.column, "equals", item.value) for item in plan.parts]
        part = sum(measure(rows, plan) for rows in chosen if len(rows))
        if not total:
            raise ToolException("The total is zero, so a share cannot be computed.")
        return {**result, "kind": "number", "value": part / total, "parts": [part, total], "percent": True}
    if plan.group_by is None:
        return {**result, "kind": "number", "value": measure(frame, plan)}

    table = grouped_measure(frame, plan)
    if table.empty:
        raise ToolException("No rows match these conditions.")
    values = table["value"]
    if plan.compute == "difference":
        return {**result, "kind": "number", "value": float(values.max() - values.min()), "parts": [float(values.max()), float(values.min())],
                "names": [values.idxmax(), values.idxmin()]}
    if plan.compute == "share":
        if not values.sum():
            raise ToolException("The total is zero, so a share cannot be computed.")
        values = values / values.sum()
    result["groups"] = len(values)
    if plan.order != "none":
        values = values.sort_values(ascending=plan.order == "lowest_first", kind="stable")
        if plan.limit:
            # Keep every group that ties with the last one shown.
            last = values.iloc[min(plan.limit, len(values)) - 1]
            values = values[values <= last] if plan.order == "lowest_first" else values[values >= last]
    return {**result, "kind": "table", "table": values.to_dict(), "rows_per_group": table["rows"].loc[values.index].to_dict(),
            "percent": plan.compute == "share"}


def is_chinese(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", text))


def describe_filters(filters: list[Filter], chinese: bool) -> str:
    words = CHINESE if chinese else ENGLISH
    if chinese:
        return "、".join(f"「{item.column}」{words[item.operator]}{'或'.join(item.values)}" for item in filters)
    return " and ".join(f"{item.column} {words[item.operator]} {' or '.join(item.values)}" for item in filters)


def describe_plan(plan: QueryPlan, chinese: bool) -> str:
    """State what is calculated from the plan itself, so that a wrong reading of the question is visible."""
    whole, part_filters = share_filters(plan)
    scope = describe_filters(whole, chinese)
    parts = [part.value for part in plan.parts]
    part = describe_filters(part_filters, chinese)
    first = plan.order == "highest_first"
    if chinese:
        text = f"只看{scope}的记录，" if scope else "用全部记录，"
        metric = "记录数" if plan.method == "count" else f"「{plan.value_column}」的{CHINESE[plan.method]}"
        if plan.task == "list_rows":
            return f"{text}按「{plan.value_column}」从{'高到低' if first else '低到高'}列出 {plan.limit or 10} 条。"
        if plan.group_by:
            text += f"按「{plan.group_by}」" + (f"的{CHINESE[plan.time_grain]}" if plan.time_grain != "none" else "") + "分组，"
        if plan.compute == "difference":
            text += f"拿{parts[0]}的{metric}减去{parts[1]}的{metric}" if parts else f"拿最高一组的{metric}减去最低一组的{metric}"
        elif plan.compute == "share":
            text += f"计算{'、'.join(parts) or (f'{part}的部分' if part else '每组')}占{metric}的百分比"
        else:
            text += f"计算{metric}"
        if plan.group_by and plan.order != "none":
            text += f"，从{'高到低' if first else '低到高'}" + (f"取前 {plan.limit} 名" if plan.limit else "排列")
        return text + "。"
    metric = "number of records" if plan.method == "count" else f"{ENGLISH.get(plan.method, plan.method)} of {plan.value_column}"
    where = f" where {scope}" if scope else ""
    if plan.task == "list_rows":
        return f"List {plan.limit or 10} records{where}, {'highest' if first else 'lowest'} {plan.value_column} first."
    if plan.compute == "difference":
        text = f"{metric} for {parts[0]} minus {parts[1]}" if parts else f"{metric} by {plan.group_by}, highest minus lowest"
    elif plan.compute == "share":
        text = f"Share of the {metric}" + (f" for {' and '.join(parts)}" if parts else f" where {part}" if part else f" by {plan.group_by}")
        where = f", among records where {scope}" if scope else ""
    else:
        text = metric + (f" by {plan.time_grain if plan.time_grain != 'none' else plan.group_by}" if plan.group_by else "")
    if plan.group_by and plan.order != "none":
        where += f", {'highest' if first else 'lowest'} first" + (f", top {plan.limit}" if plan.limit else "")
    return text[0].upper() + text[1:] + where + "."


def shown(value: float, percent: bool = False) -> str:
    if percent:
        return f"{value:.1%}"
    text = f"{value:,.{2 if abs(value) >= 1 else 4}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def describe_result(plan: QueryPlan, result: dict, chinese: bool) -> str:
    percent = result.get("percent", False)
    if result["kind"] == "rows":
        return f"符合条件的有 {result['used']:,} 条，下面列出 {len(result['rows'])} 条。" if chinese else (
            f"{result['used']:,} records match. {len(result['rows'])} are listed below.")
    if result["kind"] == "number":
        text = f"**{shown(result['value'], percent)}**"
        if "parts" in result:
            first, second = map(shown, result["parts"])
            names = result.get("names") or ([part.value for part in plan.parts] if plan.compute == "difference" else ["", ""])
            text += f"（{names[0]} {first} {'÷' if percent else '−'} {names[1]} {second}）".replace("（ ", "（").replace("  ", " ")
        text = text if chinese else text.replace("（", " (").replace("）", ")")
        return f"结果是 {text}，范围内共 {result['used']:,} 条记录。" if chinese else f"The result is {text}, from {result['used']:,} records in scope."
    lines = [f"{name}：{shown(value, percent)}" if chinese else f"{name}: {shown(value, percent)}" for name, value in result["table"].items()]
    if plan.order != "none" and plan.limit == 1:
        winners = "、".join(f"**{line}**" for line in lines)
        return f"{'最高' if plan.order == 'highest_first' else '最低'}的是 {winners}，共比较 {result['groups']} 组。" if chinese else (
            f"The {'highest' if plan.order == 'highest_first' else 'lowest'} is {winners}, out of {result['groups']} groups.")
    return "\n".join(f"- {line}" for line in lines[:25]) + (("\n\n其余各组见下表。" if chinese else "\n\nThe table below has the rest.") if len(lines) > 25 else "")
