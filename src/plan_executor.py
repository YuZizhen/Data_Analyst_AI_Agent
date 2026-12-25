"""Calculate a checked query plan with pandas, and word the result without the model."""

import re
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from src.column_meanings import code_labels
from src.query_plan import EMPTY_OPERATORS, Filter, Part, QueryPlan, is_number_column, is_period
from src.question_words import observed_labels
from src.tools.dataset import AnalysisError, date_values, finite_numbers
from src.tools.preprocessing import LIST_OPERATORS, filter_frame, missing_mask

MAX_LISTED_GROUPS = 10
NO_ROWS = "No rows match these conditions."
SPLIT = " / "
PERIOD_CODES = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}
CHINESE = {
    "is_empty": "没有填", "not_empty": "已填",
    "sum": "总和", "mean": "平均值", "median": "中位数", "min": "最小值", "max": "最大值", "std": "标准差",
    "equals": "是", "not_equals": "不是", "in": "是", "not_in": "不是", "greater_than": "大于", "at_least": "不低于",
    "less_than": "小于", "at_most": "不高于", "in_period": "在", "day": "日", "week": "周", "month": "月", "quarter": "季度", "year": "年",
}
ENGLISH = {
    "is_empty": "is empty", "not_empty": "is not empty",
    "sum": "total", "mean": "average", "std": "standard deviation", "min": "minimum", "max": "maximum",
    "equals": "is", "not_equals": "is not", "in": "is", "not_in": "is not", "greater_than": "is above", "at_least": "is at least",
    "less_than": "is below", "at_most": "is at most", "in_period": "is in",
}


def select_rows(frame: pd.DataFrame, item: Filter) -> pd.DataFrame:
    return filter_frame(frame, item.column, item.operator, filter_value(item))


def filter_value(item: Filter) -> list[str] | str | None:
    if item.operator in EMPTY_OPERATORS:
        return None
    return item.values if item.operator in LIST_OPERATORS else item.values[0]


def select_part(frame: pd.DataFrame, part: Part) -> pd.DataFrame:
    if is_period(part, frame):
        return select_rows(frame, Filter(phrase="", column=part.column, operator="in_period", values=[part.value]))
    return filter_frame(frame, part.column, "equals", part.value)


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


def labels_of(values: pd.Series) -> pd.Series:
    return values[~missing_mask(values)].astype("string").str.strip()


def measure(frame: pd.DataFrame, plan: QueryPlan) -> float:
    if plan.method == "count":
        return float(len(frame))
    if plan.method == "count_distinct":
        counts = labels_of(frame[plan.value_column]).value_counts()
        return float((counts >= max(plan.times, 1)).sum())
    values = finite_numbers(frame[plan.value_column]).dropna()
    if values.empty:
        raise AnalysisError(NO_ROWS)
    return float(getattr(values, plan.method)())


def grouped_measure(frame: pd.DataFrame, plan: QueryPlan) -> pd.DataFrame:
    if plan.time_grain != "none":
        groups = date_values(frame[plan.group_by]).dt.to_period(PERIOD_CODES[plan.time_grain]).astype("string")
    else:
        groups = labels_of(frame[plan.group_by]).reindex(frame.index)
    if plan.split_by:
        groups = groups.astype("string") + SPLIT + labels_of(frame[plan.split_by]).reindex(frame.index).astype("string")
    if plan.method == "count":
        sizes = groups.groupby(groups).size()
        return pd.DataFrame({"value": sizes.astype(float), "rows": sizes})
    if plan.method == "count_distinct":
        labels = labels_of(frame[plan.value_column])
        return pd.DataFrame({"value": labels.groupby(groups).nunique().astype(float), "rows": labels.groupby(groups).size()})
    values = finite_numbers(frame[plan.value_column])
    table = pd.DataFrame({"value": values.groupby(groups).agg(plan.method), "rows": values.groupby(groups).count()})
    return table.dropna(subset="value").astype({"value": float})


def relate(frame: pd.DataFrame, plan: QueryPlan) -> dict:
    """Compare two columns: the rank correlation of two numbers, or how far the groups explain a number."""
    first, second = plan.group_by, plan.value_column
    if first is None or second is None or first == second or any(date_values(frame[name]) is not None for name in (first, second)):
        raise AnalysisError("Two different columns are needed.")
    if not is_number_column(frame[second]):
        first, second = second, first
    if not is_number_column(frame[second]):
        raise AnalysisError("One of the columns must hold numbers.")
    values, numeric = finite_numbers(frame[second]), is_number_column(frame[first])
    groups = finite_numbers(frame[first]) if numeric else labels_of(frame[first]).reindex(frame.index)
    both = values.notna() & groups.notna()
    values, groups = values[both].astype(float), groups[both]
    if len(values) < 3 or groups.nunique() < 2 or values.nunique() < 2:
        raise AnalysisError(NO_ROWS)
    result = {"kind": "relationship", "used": int(both.sum()), "columns": [first, second], "numeric": numeric, "levels": int(groups.nunique())}
    if numeric:
        strength = float(groups.astype(float).rank().corr(values.rank()))
        if groups.nunique() > MAX_LISTED_GROUPS:
            groups = pd.qcut(groups.astype(float), 4, duplicates="drop").map(lambda part: f"{shown(max(part.left, float(finite_numbers(frame[first]).min())))} – {shown(part.right)}")
    else:
        spread = ((values - values.mean()) ** 2).sum()
        strength = float(((values.groupby(groups).transform("mean") - values.mean()) ** 2).sum() / spread) ** 0.5
    means = values.groupby(groups, observed=True).mean()
    if not numeric:
        means = means.sort_values(ascending=False)
    return {**result, "strength": strength, "table": {shown(name) if isinstance(name, (int, float)) else str(name): float(value) for name, value in means.items()}}


def spread(frame: pd.DataFrame, plan: QueryPlan) -> dict:
    """Describe how the values of a column are spread, for all records or for every group."""
    values = finite_numbers(frame[plan.value_column]).dropna().astype(float)
    if values.empty:
        raise AnalysisError(NO_ROWS)
    result = {"kind": "distribution", "used": len(values), "median": float(values.median()), "min": float(values.min()), "max": float(values.max()),
              "low": float(values.quantile(.25)), "high": float(values.quantile(.75))}
    if plan.group_by:
        groups = labels_of(frame[plan.group_by]).reindex(values.index)
        medians = values.groupby(groups).median().sort_values(ascending=False)
        result.update(table=medians.to_dict(), rows_per_group=values.groupby(groups).size().reindex(medians.index).to_dict())
    return result


def run_plan(plan: QueryPlan, frame: pd.DataFrame) -> dict:
    """Return a number, a table of groups, the selected records, how values are spread, or how two columns are related."""
    if plan.task in {"relationship", "distribution_chart"}:
        rows = select_all(frame.drop_duplicates() if plan.distinct else frame, [*plan.scope, *plan.filters])
        return relate(rows, plan) if plan.task == "relationship" else spread(rows, plan)
    if plan.task in {"factors", "prediction"}:
        # The equal conditions of a prediction describe the one case, not the records to learn from.
        limits = [item for item in plan.filters if plan.task == "factors" or item.operator != "equals"]
        return {"kind": plan.task, "used": len(select_all(frame, [*plan.scope, *limits]))}
    if plan.task not in {"aggregate", "list_rows"}:
        return {"kind": plan.task}
    whole, part_filters = share_filters(plan)
    if plan.distinct:
        frame = frame.drop_duplicates()
    frame = select_all(frame, [*plan.scope, *whole])
    if plan.task == "list_rows":
        if plan.order != "none":
            order = finite_numbers(frame[plan.value_column]).dropna().sort_values(ascending=plan.order == "lowest_first", kind="stable")
            frame = frame.loc[order.index]
        shown_columns = frame[plan.columns] if plan.columns else frame
        result = {"kind": "rows", "rows": shown_columns.head(plan.limit or 10).to_dict(orient="records"), "used": len(frame)}
        if plan.order != "none" and plan.limit == 1 and len(frame):
            result.update(value=float(order.iloc[0]), tied=int((order == order.iloc[0]).sum()))
        return result
    result = {"used": len(frame)}
    if plan.compute == "difference" and plan.parts:
        first, second = (measure(select_part(frame, part), plan) for part in plan.parts)
        return {**result, "kind": "number", "value": first - second, "parts": [first, second]}
    if plan.compute == "share" and not plan.group_by:
        total = measure(frame, plan)
        chosen = [select_all(frame, part_filters)] if part_filters else [select_part(frame, item) for item in plan.parts]
        part = sum(measure(rows, plan) for rows in chosen if len(rows))
        if not total:
            raise AnalysisError("The total is zero, so a share cannot be computed.")
        return {**result, "kind": "number", "value": part / total, "parts": [part, total], "percent": True}
    if plan.group_by is None:
        extra = {"everyone": measure(frame, plan.model_copy(update={"times": 0}))} if plan.times else {}
        return {**result, "kind": "number", "value": measure(frame, plan), **extra}

    table = grouped_measure(frame, plan)
    if table.empty:
        raise AnalysisError(NO_ROWS)
    values = table["value"]
    if plan.compute == "difference":
        return {**result, "kind": "number", "value": float(values.max() - values.min()), "parts": [float(values.max()), float(values.min())],
                "names": [values.idxmax(), values.idxmin()]}
    if plan.compute == "share":
        if not values.sum():
            raise AnalysisError("The total is zero, so a share cannot be computed.")
        if plan.parts:
            # The share of one label within every group, such as the cancelled orders of each region.
            chosen = pd.concat([select_part(frame, item) for item in plan.parts])
            found = grouped_measure(chosen, plan)["value"] if len(chosen) else pd.Series(dtype=float)
            values = found.reindex(values.index).fillna(0) / values.where(values != 0)
            values = values.dropna()
        else:
            values = values / values.sum()
    result["groups"] = len(values)
    if plan.order != "none":
        values = values.sort_values(ascending=plan.order == "lowest_first", kind="stable")
        if plan.within and plan.limit:
            outer = pd.Series([str(name).partition(SPLIT)[0] for name in values.index], index=values.index)
            values = values.groupby(outer, sort=False).head(plan.limit).sort_index()
        elif plan.limit:
            # Keep every group that ties with the last one shown.
            last = values.iloc[min(plan.limit, len(values)) - 1]
            values = values[values <= last] if plan.order == "lowest_first" else values[values >= last]
    return {**result, "kind": "table", "table": values.to_dict(), "rows_per_group": table["rows"].loc[values.index].to_dict(),
            "percent": plan.compute == "share"}


def name_codes(result: dict, plan: QueryPlan, frame: pd.DataFrame) -> dict:
    """Put the known meaning next to every code that names a group."""
    if not plan.group_by or result["kind"] != "table" or not (known := code_labels(frame, plan.group_by)):
        return result
    names = {name: f"{name}（{known[int(float(name))]}）" for name in result["table"] if name.replace(".", "").isdigit() and int(float(name)) in known}
    return {**result, **{part: {names.get(name, name): value for name, value in result[part].items()} for part in ("table", "rows_per_group")}}


def describe_gaps(plan: QueryPlan, frame: pd.DataFrame, chinese: bool) -> str:
    """Say how many records in scope could not count because a value is missing."""
    rows = select_all(frame.drop_duplicates() if plan.distinct else frame, [*plan.scope, *share_filters(plan)[0]])
    used = [plan.value_column if plan.task in {"relationship", "distribution_chart", "factors", "prediction"} or plan.method != "count" else None, plan.group_by, plan.split_by, *(part.column for part in plan.parts)]
    gaps = [(name, int(missing_mask(rows[name]).sum())) for name in dict.fromkeys(name for name in used if name)]
    # Records without a value in a filtered column may belong to the selection as well.
    for item in [*plan.scope, *plan.filters]:
        if item.operator not in EMPTY_OPERATORS and item.column not in used:
            others = select_all(frame, [other for other in [*plan.scope, *plan.filters] if other.column != item.column])
            gaps.append((item.column, int(missing_mask(others[item.column]).sum())))
    gaps = [(name, count) for name, count in gaps if count]
    if chinese:
        return "".join(f"有 {count:,} 条没有填「{name}」，没有算进去。" for name, count in gaps)
    return " ".join(f"{count:,} records have no value for {name} and are not counted." for name, count in gaps)


def is_chinese(text: str, frame: pd.DataFrame) -> bool:
    """Tell the language of a text. "What is the average 工资?" is English that names a Chinese column."""
    if not re.search(r"[\u3400-\u9fff]", text):
        return False
    named = {str(name) for name in frame.columns} | {label for candidates in observed_labels(frame).values() for _, label in candidates}
    for name in sorted(named, key=len, reverse=True):
        text = text.replace(name, " ")
    return bool(re.search(r"[\u3400-\u9fff]", text)) or not re.search(r"[a-z]{2}", text, re.I)


def describe_filters(filters: list[Filter], chinese: bool) -> str:
    words = CHINESE if chinese else ENGLISH
    if chinese:
        return "、".join(f"「{item.column}」{words[item.operator]}{'或'.join(item.values)}" for item in filters)
    return " and ".join(f"{item.column} {words[item.operator]} {' or '.join(item.values)}".rstrip() for item in filters)


def part_name(part: Part, chinese: bool) -> str:
    """A bare code such as 2 says nothing without its column."""
    if not part.value.isdigit() or len(part.value) == 4:
        return part.value
    return f"{part.column}={part.value}"


def describe_plan(plan: QueryPlan, chinese: bool) -> str:
    """State what is calculated from the plan itself, so that a wrong reading of the question is visible."""
    whole, part_filters = share_filters(plan)
    scope = describe_filters([*plan.scope, *whole], chinese)
    parts = [part_name(part, chinese) for part in plan.parts]
    part = describe_filters(part_filters, chinese)
    first = plan.order == "highest_first"
    if chinese:
        text = ("去掉重复的行，" if plan.distinct else "") + (f"只看{scope}的记录，" if scope else "用全部记录，")
        metric = describe_metric(plan, chinese)
        if plan.task == "list_rows" and plan.order == "none":
            return f"{text}列出前 {plan.limit or 10} 条。"
        if plan.task == "distribution_chart":
            return f"{text}看「{plan.value_column}」的分布" + (f"，按「{plan.group_by}」分开。" if plan.group_by else "。")
        if plan.task == "factors":
            return f"{text}比较其他各列和「{plan.value_column}」的关系有多大。"
        if plan.task == "prediction":
            return f"{text}用其他列来预测「{plan.value_column}」。"
        if plan.task == "list_rows":
            return f"{text}按「{plan.value_column}」从{'高到低' if first else '低到高'}列出 {plan.limit or 10} 条。"
        if plan.task == "relationship":
            return f"{text}看「{plan.group_by}」和「{plan.value_column}」有没有关系。"
        if plan.group_by:
            text += (f"按「{plan.group_by}」" + (f"的{CHINESE[plan.time_grain]}" if plan.time_grain != "none" else "")
                     + (f"和「{plan.split_by}」的每种组合" if plan.split_by else "") + "分组，")
        if plan.compute == "difference":
            text += f"拿{parts[0]}的{metric}减去{parts[1]}的{metric}" if parts else f"拿最高一组的{metric}减去最低一组的{metric}"
        elif plan.compute == "share":
            text += "算出每组里" if plan.group_by and plan.parts else "计算"
            text += f"{'、'.join(f'「{part}」' for part in parts) or (f'{part}的部分' if part else '每组')}占{metric}的百分比"
        else:
            text += f"计算{metric}"
        if plan.group_by and plan.order != "none":
            text += f"，从{'高到低' if first else '低到高'}" + (f"{f'在每个「{plan.group_by}」里' if plan.within else ''}取前 {plan.limit} 名" if plan.limit else "排列")
        return text + "。"
    metric = describe_metric(plan, chinese)
    where = (f" where {scope}" if scope else "") + (", without repeated rows" if plan.distinct else "")
    if plan.task == "list_rows" and plan.order == "none":
        return f"List the first {plan.limit or 10} records{where}."
    if plan.task == "distribution_chart":
        return f"How the values of {plan.value_column} are spread{f' by {plan.group_by}' if plan.group_by else ''}{where}."
    if plan.task == "factors":
        return f"How closely the other columns are related to {plan.value_column}{where}."
    if plan.task == "prediction":
        return f"Predict {plan.value_column} from the other columns{where}."
    if plan.task == "list_rows":
        return f"List {'one record' if plan.limit == 1 else f'{plan.limit or 10} records'}{where}, {'highest' if first else 'lowest'} {plan.value_column} first."
    if plan.task == "relationship":
        return f"Whether {plan.group_by} and {plan.value_column} are related{where}."
    if plan.compute == "difference":
        text = f"{metric} for {parts[0]} minus {parts[1]}" if parts else f"{metric} by {plan.group_by}, highest minus lowest"
    elif plan.compute == "share":
        text = f"Share of the {metric}" + (f" for {' and '.join(parts)}" + (f" within each {plan.group_by}" if plan.group_by else "") if parts else f" where {part}" if part else f" by {plan.group_by}")
        where = f", among records where {scope}" if scope else ""
    else:
        text = metric + (f" by {plan.time_grain if plan.time_grain != 'none' else plan.group_by}" + (f" and {plan.split_by}" if plan.split_by else "") if plan.group_by else "")
    if plan.group_by and plan.order != "none":
        where += f", {'highest' if first else 'lowest'} first" + (f", top {plan.limit}{f' of each {plan.group_by}' if plan.within else ''}" if plan.limit else "")
    return text[0].upper() + text[1:] + where + "."


def shown(value: float, percent: bool = False) -> str:
    """Round halves up, as people do by hand."""
    exact = Decimal(repr(float(value)))
    if percent:
        return f"{(exact * 100).quantize(Decimal('0.1'), ROUND_HALF_UP)}%"
    text = f"{exact.quantize(Decimal('0.01' if abs(value) >= 1 else '0.0001'), ROUND_HALF_UP):,f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def describe_metric(plan: QueryPlan, chinese: bool) -> str:
    if plan.method == "count":
        return "记录数" if chinese else "number of records"
    if plan.method == "count_distinct":
        if plan.times:
            return f"出现 {plan.times} 次及以上的「{plan.value_column}」的个数" if chinese else f"number of values of {plan.value_column} that appear at least {plan.times} times"
        return f"不同「{plan.value_column}」的个数" if chinese else f"number of different values of {plan.value_column}"
    return f"「{plan.value_column}」的{CHINESE[plan.method]}" if chinese else f"{ENGLISH.get(plan.method, plan.method)} of {plan.value_column}"


def describe_number(plan: QueryPlan, result: dict, chinese: bool) -> str:
    metric, value = describe_metric(plan, chinese), result["value"]
    if "parts" not in result:
        if plan.method == "count":
            return f"一共有 **{shown(value)}** 条记录。" if chinese else f"There are **{shown(value)}** records."
        if plan.times:
            share = f"{value / result['everyone']:.1%}" if result["everyone"] else "0%"
            return (f"有 **{shown(value)}** 个「{plan.value_column}」出现了 {plan.times} 次及以上，占全部 {shown(result['everyone'])} 个的 {share}。" if chinese
                    else f"**{shown(value)}** values of {plan.value_column} appear at least {plan.times} times, {share} of all {shown(result['everyone'])}.")
        if plan.method == "count_distinct":
            return f"一共有 **{shown(value)}** 个不同的「{plan.value_column}」。" if chinese else f"There are **{shown(value)}** different values of {plan.value_column}."
        return f"{metric}是 **{shown(value)}**。" if chinese else f"The {metric} is **{shown(value)}**."
    first, second = map(shown, result["parts"])
    if result.get("percent"):
        return f"占比是 **{shown(value, True)}**（{first} ÷ {second}）。" if chinese else f"The share is **{shown(value, True)}** ({first} ÷ {second})."
    names = result.get("names") or [part_name(part, chinese) for part in plan.parts]
    working = f"{names[0]} {first} − {names[1]} {second}"
    if not value:
        return f"{names[0]}和{names[1]}的{metric}一样（{working}）。" if chinese else f"The {metric} is the same for {names[0]} and {names[1]} ({working})."
    base = result["parts"][1]
    relative = f"{abs(value) / base:.1%}" if base > 0 and result["parts"][0] >= 0 else ""
    if chinese:
        relative = relative and f"，也就是{'高' if value > 0 else '低'} {relative}"
        return f"{names[0]}的{metric}比{names[1]}{'高' if value > 0 else '低'} **{shown(abs(value))}**{relative}（{working}）。"
    relative = relative and f", or {relative},"
    return f"The {metric} for {names[0]} is **{shown(abs(value))}**{relative} {'higher' if value > 0 else 'lower'} than for {names[1]} ({working})."


def describe_relationship(result: dict, chinese: bool) -> str:
    """Say how strong the relationship is in plain words, and show the averages behind it."""
    first, second = result["columns"]
    strength, size = result["strength"], abs(result["strength"])
    level = sum(size >= limit for limit in (.1, .3, .5))
    lines = "\n".join(f"- {name}{'：' if chinese else ': '}{shown(value)}" for name, value in result["table"].items())
    if chinese:
        words = ("几乎没有关系", "只有很弱的关系", "有中等程度的关系", "有比较强的关系")[level]
        direction = "" if not level or not result["numeric"] else f"，「{first}」越高，「{second}」往往越{'高' if strength > 0 else '低'}"
        measured = f"{'相关系数' if result['numeric'] else '关联强度'} {strength:.2f}，{'范围 -1 到 1' if result['numeric'] else '范围 0 到 1'}，越接近 0 越没关系"
        caution = "这只说明两者是否一起变化，不说明谁导致谁。" if level else ""
        return f"「{first}」和「{second}」**{words}**{direction}（{measured}）。{caution}\n\n不同「{first}」下，「{second}」的平均值：\n{lines}"
    words = ("are practically unrelated", "are only weakly related", "are moderately related", "are strongly related")[level]
    direction = "" if not level or not result["numeric"] else f". When {first} is higher, {second} tends to be {'higher' if strength > 0 else 'lower'}"
    measured = f"{'correlation' if result['numeric'] else 'strength'} {strength:.2f}, from {'-1' if result['numeric'] else '0'} to 1, where 0 means none"
    caution = " This does not show that one causes the other." if level else ""
    return f"{first} and {second} **{words}**{direction} ({measured}).{caution}\n\nAverage {second} by {first}:\n{lines}"


def describe_spread(plan: QueryPlan, result: dict, chinese: bool) -> str:
    median, low, high, least, most = (shown(result[name]) for name in ("median", "low", "high", "min", "max"))
    if chinese:
        text = f"「{plan.value_column}」的中位数是 **{median}**，一半的记录在 {low} 到 {high} 之间，最小 {least}，最大 {most}。"
        groups = f"\n\n各「{plan.group_by}」的中位数：\n" if plan.group_by else ""
    else:
        text = f"The median of {plan.value_column} is **{median}**. Half of the records are between {low} and {high}, the smallest is {least} and the largest {most}."
        groups = f"\n\nMedian by {plan.group_by}:\n" if plan.group_by else ""
    return text + groups + "\n".join(f"- {name}{'：' if chinese else ': '}{shown(value)}" for name, value in list(result.get("table", {}).items())[:MAX_LISTED_GROUPS])


def describe_result(plan: QueryPlan, result: dict, chinese: bool) -> str:
    percent = result.get("percent", False)
    if result["kind"] == "rows" and "tied" in result:
        side, value, tied = plan.order == "highest_first", shown(result["value"]), result["tied"]
        if chinese:
            others = f"有 {tied:,} 条并列，下面列出其中一条。" if tied > 1 else "就是下面这一条。"
            return f"「{plan.value_column}」最{'高' if side else '低'}的是 **{value}**，{others}"
        others = f"{tied:,} records share it, and one of them is listed below." if tied > 1 else "It is the record below."
        return f"The {'highest' if side else 'lowest'} {plan.value_column} is **{value}**. {others}"
    if result["kind"] == "rows":
        return f"符合条件的有 {result['used']:,} 条，下面列出 {len(result['rows'])} 条。" if chinese else (
            f"{result['used']:,} records match. {len(result['rows'])} are listed below.")
    if result["kind"] == "number":
        return describe_number(plan, result, chinese)
    if result["kind"] == "relationship":
        return describe_relationship(result, chinese)
    if result["kind"] == "distribution":
        return describe_spread(plan, result, chinese)
    lines = [f"{name}：{shown(value, percent)}" if chinese else f"{name}: {shown(value, percent)}" for name, value in result["table"].items()]
    if plan.order != "none" and plan.limit == 1 and not plan.within:
        winners = "、".join(f"**{line}**" for line in lines)
        return f"{'最高' if plan.order == 'highest_first' else '最低'}的是 {winners}，共比较 {result['groups']} 组。" if chinese else (
            f"The {'highest' if plan.order == 'highest_first' else 'lowest'} is {winners}, out of {result['groups']} groups.")
    if len(lines) <= MAX_LISTED_GROUPS:
        return "\n".join(f"- {line}" for line in lines)
    values = result["table"]
    top, bottom = (f"**{name}{'：' if chinese else ': '}{shown(values[name], percent)}**" for name in (max(values, key=values.get), min(values, key=values.get)))
    if chinese:
        return f"共 {len(lines)} 组，最高的是 {top}，最低的是 {bottom}。各组的数值见下表。"
    return f"There are {len(lines)} groups. The highest is {top} and the lowest is {bottom}. The table below lists every group."
