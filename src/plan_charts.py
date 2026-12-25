"""Draw the result of a query plan. The form follows from the result, unless the question names one."""

import re
from inspect import signature
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.column_meanings import explain_names
from src.plan_executor import PERIOD_CODES, SPLIT, describe_filters, describe_metric, labels_of, name_codes, run_plan, select_all, shown
from src.query_plan import QueryPlan, is_number_column
from src.question_words import TEXT_ONLY
from src.reports import render_report
from src.tools.dataset import finite_numbers

CHART_COLOR = "#147d83"
QUIET_COLOR = "#9fc5c8"  # The groups next to the one that the question asks for.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
BOX_STYLE = {"boxprops": {"facecolor": QUIET_COLOR, "edgecolor": CHART_COLOR}, "medianprops": {"color": CHART_COLOR, "linewidth": 2},
             "whiskerprops": {"color": CHART_COLOR}, "capprops": {"color": CHART_COLOR}}
MAX_BARS = 25
SIDEWAYS = {"orientation": "horizontal"} if "orientation" in signature(Axes.boxplot).parameters else {"vert": False}  # Matplotlib 3.10 renamed it.
MAX_SLICES = 6
MAX_POINTS = 5_000
MAX_STACKS = 10
MAX_LABEL = 22

DRAW = r"(?:请|帮我|给我|能不能|可以|麻烦|再)*(?:画|绘制|绘|生成|做|出|输出|展示|作)(?:一下|成|出|个|一)*(?:[张个幅份])?"
CHINESE_FORMS = (
    (re.compile(r"(?:的)?(?:散点图)"), "有没有关系", "auto"),
    (re.compile(r"(?:的)?(?:分布)?(?:直方图|箱线图|箱型图|分布图)"), "的分布", "auto"),
    (re.compile(r"(?:的)?(?:变化)?(?:趋势图|走势图|折线图|曲线图|线图)"), "的趋势", "line"),
    (re.compile(r"(?:的)?(?:占比)?(?:饼状?图|扇形图|环形图)"), "的占比", "pie"),
    (re.compile(r"(?:的)?(?:柱状?图|柱形图|条形图|对比图)"), "", "bar"),
    (re.compile(r"(?:的)?(?:图表|图像|图形|可视化|图(?![书纸片案库]))"), "", "auto"),
)
ENGLISH_FORMS = (
    (re.compile(r"\bscatter ?(?:plot|chart|graph)?(?: of| for)?\b", re.I), "relationship between", "auto"),
    (re.compile(r"\b(?:histogram|box ?plot)s?(?: of| for)?\b", re.I), "distribution of", "auto"),
    (re.compile(r"\b(?:line (?:chart|graph|plot))(?: of| for| showing)?\b", re.I), "trend of", "line"),
    (re.compile(r"\bpie (?:chart|graph)(?: of| for| showing)?\b", re.I), "share of", "pie"),
    (re.compile(r"\b(?:bar|column) (?:chart|graph|plot)(?: of| for| showing)?\b", re.I), "", "bar"),
    (re.compile(r"\b(?:chart|graph|plot|figure)(?: of| for| showing)\b", re.I), "", "auto"),
)
DRAWN_AT_END = re.compile(r"[\s,，]*(?:并|再|然后|都|用图|帮我|给我)*(?:画(?:出来|一下|个?图|成图)|(?:可视化|图示)(?:一下|出来)?)(?:看看|给我看)?[。.!！?？\s]*$")
SHOWS_SHAPE = re.compile(r"趋势|走势|分布(?!式|在)|变化情况|\b(?:trends?|distribution|plot|chart|graph|draw|visuali[sz]e)\b", re.I)
NOTHING_NAMED = re.compile(r"(?:[那请用按把将换改画成为它这个张上面刚才的结果数据一下来看吧吗呢可以能帮我给我再\s,，。?？]|柱状?|折线|饼状?|条形|的?(?:趋势|占比|分布))*"
                           r"|(?:(?:can you|please|now|draw|plot|chart|graph|show|make|visuali[sz]e|it|that|this|the|results?|me|as|an?|in|to|of|trend|share|again)\W*)*", re.I)


def read_chart(question: str) -> tuple[str, str]:
    """Return the question without the words for drawing, and the form of the chart that it asks for."""
    plain = TEXT_ONLY.sub("", question)
    if plain != question:
        return re.sub(r"^[\s,，。]+|[\s,，]+$", "", plain) or question, ""
    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    text, chart = question, ""
    if chinese and (drawn := DRAWN_AT_END.search(question)) and drawn.start():
        return question[:drawn.start()].strip(" ,，、的"), "auto"
    for pattern, replacement, form in CHINESE_FORMS if chinese else ENGLISH_FORMS:
        if form == "line" and "走势" in pattern.sub("", text):
            replacement = ""
        if pattern.search(text):
            named = pattern.sub("" if replacement and replacement.strip("的 of") in text.replace(pattern.search(text)[0], "") else replacement, text, count=1)
            text, chart = named, form
            break
    if chart and chinese:
        text = re.sub(DRAW, "", text, count=1)
    elif chart:
        text = re.sub(r"\b(?:please |can you )?(?:draw|make|create|generate|give|plot|show)(?: me)?(?: an?| the)?\b", "", text, count=1, flags=re.I)
    elif SHOWS_SHAPE.search(text):
        chart = "auto"
    elif chinese and re.match(rf"{DRAW}(?!去|来|多|少|错)", text) and re.match(r"(?:请|帮我|给我|能不能|可以|麻烦|再)*(?:画|绘制)", text):
        text, chart = re.sub(DRAW, "", text, count=1), "auto"
    return re.sub(r"\s+", " ", text).strip(" ,，、的") if chart else question, chart


def names_nothing(text: str) -> bool:
    """Recognize "画成图", which asks to draw the previous answer."""
    return bool(NOTHING_NAMED.fullmatch(text))


def can_draw(plan: QueryPlan, result: dict) -> bool:
    kind = result["kind"]
    if kind == "table":
        return len(result["table"]) > 1 or result["groups"] > 1
    if kind == "rows":
        return bool(plan.value_column) and len(result["rows"]) > 1
    return kind in {"distribution", "relationship"} or kind == "number" and "parts" in result


def suits_pie(plan: QueryPlan, result: dict) -> bool:
    """Slices are parts of a whole, which averages and other single figures are not."""
    if result["kind"] == "table":
        return (plan.method in {"sum", "count"} and not plan.parts and plan.time_grain == "none" and not plan.within and len(result["table"]) == result["groups"] <= MAX_SLICES
                and min(result["table"].values()) >= 0)
    return result["kind"] == "number" and bool(result.get("percent"))


def draw_plan(plan: QueryPlan, frame: pd.DataFrame, output_dir: Path, source: str, chinese: bool) -> dict:
    """Calculate the plan again and draw it. Return the title and the path of the image."""
    rows = select_all(frame.drop_duplicates() if plan.distinct else frame, [*plan.scope, *plan.filters]) if plan.task in {"relationship", "distribution_chart"} else None
    winner = plan.limit == 1 and plan.group_by and not plan.within
    result = name_codes(run_plan(plan.model_copy(update={"limit": None}) if winner else plan, frame), plan, frame)
    height, note = 5.6, ""
    title = explain_names(chart_title(plan, chinese), frame, chinese).replace("「", "").replace("」", "")
    names = {name: explain_names(f"「{name}」" if chinese else name, frame, chinese).strip("「」") for name in (plan.value_column, plan.group_by) if name}
    if result["kind"] == "relationship":
        draw = draw_points(rows, plan, result, names)
    elif result["kind"] == "distribution":
        draw = draw_boxes(rows, plan, result, names) if plan.group_by else draw_histogram(rows, plan, names, chinese)
    elif result["kind"] == "table" and plan.time_grain != "none" and plan.chart != "bar":
        draw = draw_lines(result, plan)
    else:
        values = bars_of(plan, result, chinese)
        if plan.chart == "pie" and suits_pie(plan, result):
            draw = draw_pie(values)
        else:
            if len(values) > MAX_BARS:
                note = f"共 {len(values)} 组，图里只画了前 {MAX_BARS} 组" if chinese else f"The first {MAX_BARS} of {len(values)} groups"
                values = dict(list(values.items())[:MAX_BARS])
            height = max(4.6, 2.6 + len(values) * .32)
            draw = draw_bars(values, percent=result.get("percent", False) and result["kind"] == "table", winner=bool(winner))
    scope = describe_filters([*plan.scope, *plan.filters], chinese)
    scope = explain_names(scope, frame, chinese).replace("「", "").replace("」", "")
    used = f"用到 {result['used']:,} 条记录" if chinese else f"{result['used']:,} records"
    subtitle = " · ".join(filter(None, [f"只看{scope}" if chinese and scope else scope, used, note]))
    return render_report(output_dir, plan.task.replace("_", "-"), title, subtitle, f"{'数据来源：' if chinese else 'Source: '}{source}", draw, height=height)


def chart_title(plan: QueryPlan, chinese: bool) -> str:
    if plan.task == "relationship":
        return f"「{plan.group_by}」和「{plan.value_column}」" if chinese else f"{plan.value_column} by {plan.group_by}"
    if plan.task == "distribution_chart":
        return f"「{plan.value_column}」的分布" if chinese else f"Distribution of {plan.value_column}"
    if plan.task == "list_rows":
        most = plan.order != "lowest_first"
        return f"「{plan.value_column}」最{'高' if most else '低'}的记录" if chinese else f"{'Highest' if most else 'Lowest'} {plan.value_column}"
    metric = describe_metric(plan, chinese)
    if plan.compute == "share":
        metric = f"{metric}占比" if chinese else f"Share of the {metric}"
    if not plan.group_by:
        return metric if chinese else metric[0].upper() + metric[1:]
    grain = {"day": "日", "week": "周", "month": "月", "quarter": "季度", "year": "年"}.get(plan.time_grain)
    if chinese:
        return f"每{grain}的{metric}" if grain else f"各「{plan.group_by}」的{metric}" + (f"（按「{plan.split_by}」细分）" if plan.split_by else "")
    return f"{metric[0].upper()}{metric[1:]} by {plan.group_by if plan.time_grain == 'none' else plan.time_grain}"


def bars_of(plan: QueryPlan, result: dict, chinese: bool) -> dict[str, float]:
    if result["kind"] == "table":
        return {str(name): value for name, value in result["table"].items()}
    if result["kind"] == "rows":
        labels = next((name for name in result["rows"][0] if name != plan.value_column and len({str(row[name]) for row in result["rows"]}) == len(result["rows"])), None)
        found = {}
        for number, row in enumerate(result["rows"], 1):
            name = str(row[labels]) if labels else f"第 {number} 条" if chinese else f"No. {number}"
            found[name] = float(finite_numbers(pd.Series([row[plan.value_column]])).iloc[0])
        return found
    first, second = result["parts"]
    if result.get("percent"):
        part = "、".join(item.value for item in plan.parts) or ("符合条件的" if chinese else "Matching")
        return {part: first, "其他" if chinese else "Others": second - first}
    names = result.get("names") or [item.value for item in plan.parts]
    return {names[0]: first, names[1]: second}


def clipped(name) -> str:
    name = str(name)
    return name if len(name) <= MAX_LABEL else f"{name[:MAX_LABEL - 1]}…"


def readable(axis, percent: bool = False):
    axis.set_major_formatter(PercentFormatter(xmax=1) if percent else FuncFormatter(lambda value, _: f"{value:,.10g}"))


def draw_bars(values: dict, *, percent: bool, winner: bool):
    def draw(axes):
        numbers = list(values.values())
        colors = [CHART_COLOR if not winner or value == numbers[0] else QUIET_COLOR for value in numbers]
        bars = axes.barh(range(len(numbers)), numbers, color=colors, height=.62)
        axes.set_yticks(range(len(numbers)), [clipped(name) for name in values])
        axes.invert_yaxis()
        axes.grid(False, axis="y")
        axes.bar_label(bars, labels=[shown(value, percent) for value in numbers], color="#243b53", padding=5)
        axes.margins(x=.16)
        readable(axes.xaxis, percent)
    return draw


def draw_pie(values: dict):
    def draw(axes):
        total = sum(values.values())
        axes.pie(list(values.values()), labels=[f"{clipped(name)}  {value / total:.1%}" for name, value in values.items()], startangle=90, counterclock=False,
                 colors=SERIES_COLORS, wedgeprops={"linewidth": 2, "edgecolor": "white"}, textprops={"color": "#243b53"})
        axes.set_aspect("equal")
    return draw


def draw_lines(result: dict, plan: QueryPlan):
    """Draw one line, or one for each of the largest groups. A period without records breaks the line instead of counting as zero."""
    table = pd.Series(result["table"], dtype=float)
    parts = [str(name).split(SPLIT, 1) if plan.split_by else (str(name), "") for name in table.index]
    code = PERIOD_CODES[plan.time_grain]
    periods = pd.PeriodIndex([pd.Period(name.split("/")[0], code) for name, _ in parts])
    wide = pd.DataFrame({"period": periods, "series": [series for _, series in parts], "value": table.to_numpy()}).pivot(index="period", columns="series", values="value")
    wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq=code))
    largest = wide.sum().sort_values(ascending=False).index[:len(SERIES_COLORS)]

    def draw(axes):
        for color, series in zip(SERIES_COLORS if plan.split_by else (CHART_COLOR,), largest):
            axes.plot(wide.index.start_time, wide[series], color=color, marker="o", markersize=4, linewidth=2, label=clipped(series))
        locator = AutoDateLocator(minticks=3, maxticks=8)
        axes.xaxis.set_major_locator(locator)
        axes.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        if plan.split_by:
            axes.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), labelcolor="#243b53")
        readable(axes.yaxis, result["percent"])
    return draw


def draw_histogram(rows: pd.DataFrame, plan: QueryPlan, names: dict, chinese: bool):
    values = finite_numbers(rows[plan.value_column]).dropna().astype(float)

    def draw(axes):
        bins = min(30, max(5, round(len(values) ** .5)))
        if values.mod(1).eq(0).all() and values.nunique() <= 20:
            bins = [value - .5 for value in range(int(values.min()), int(values.max()) + 2)] if values.max() - values.min() <= 40 else bins
        axes.hist(values, bins=bins, color=CHART_COLOR, edgecolor="white", linewidth=1.5)
        axes.set(xlabel=names[plan.value_column], ylabel="记录数" if chinese else "Records")
        axes.grid(False, axis="x")
        readable(axes.xaxis)
        readable(axes.yaxis)
    return draw


def draw_boxes(rows: pd.DataFrame, plan: QueryPlan, result: dict, names: dict):
    column, group = plan.value_column, plan.group_by
    values = finite_numbers(rows[column]).dropna().astype(float)
    groups = labels_of(rows[group]).reindex(values.index)
    order = values.groupby(groups).size().nlargest(MAX_BARS // 2).index
    order = [name for name in result.get("table", {}) if name in set(order)] or list(order)

    def draw(axes):
        axes.boxplot([values[(groups == name).fillna(False)].to_numpy() for name in order], **SIDEWAYS, showfliers=False, patch_artist=True, **BOX_STYLE)
        axes.set_yticks(range(1, len(order) + 1), [clipped(name) for name in order])
        axes.invert_yaxis()
        axes.set_xlabel(names[column])
        axes.grid(False, axis="y")
        readable(axes.xaxis)
    return draw


def draw_stacks(both: pd.DataFrame, x_name: str, y_name: str):
    steps = sorted(both["x"].unique())

    def draw(axes):
        axes.boxplot([both.loc[both["x"] == step, "y"].to_numpy() for step in steps], showfliers=False, patch_artist=True, **BOX_STYLE)
        axes.set_xticks(range(1, len(steps) + 1), [shown(step) for step in steps])
        axes.set(xlabel=x_name, ylabel=y_name)
        axes.grid(False, axis="x")
        readable(axes.yaxis)
    return draw


def stacks_up(result: dict) -> bool:
    """Tell whether the points of a scatter plot would hide each other in a few columns."""
    return result["kind"] == "relationship" and result["numeric"] and result["levels"] <= MAX_STACKS < result["used"] / 10


def draw_points(rows: pd.DataFrame, plan: QueryPlan, result: dict, names: dict):
    first, second = result["columns"]
    if not (is_number_column(rows[first]) and is_number_column(rows[second])):
        return draw_boxes(rows, plan.model_copy(update={"group_by": first, "value_column": second}), result, names)
    both = pd.DataFrame({"x": finite_numbers(rows[first]), "y": finite_numbers(rows[second])}).dropna().astype(float)
    if stacks_up(result):
        # A score from 1 to 5 would stack its points into columns that hide everything.
        return draw_stacks(both, names[first], names[second])
    both = both.sample(MAX_POINTS, random_state=1) if len(both) > MAX_POINTS else both

    def draw(axes):
        axes.scatter(both["x"], both["y"], s=32, color=CHART_COLOR, alpha=.6, edgecolors="white", linewidths=.6)
        axes.set(xlabel=names[first], ylabel=names[second])
        readable(axes.xaxis)
        readable(axes.yaxis)
    return draw


def draw_shares(evidence: dict, frame: pd.DataFrame, output_dir: Path, source: str, chinese: bool) -> dict:
    """Draw how much each column matters for a prediction."""
    def named(name):
        return explain_names(f"「{name}」" if chinese else name, frame, chinese).strip("「」")

    values = {named(item["field"]): item["share"] for item in evidence["factors"]}
    if evidence["other"]["count"]:
        values[f"其他 {evidence['other']['count']} 列" if chinese else f"{evidence['other']['count']} other columns"] = evidence["other"]["share"]
    title = f"预测{named(evidence['target'])}时各列的重要性" if chinese else f"Importance for predicting {named(evidence['target'])}"
    subtitle = (f"用到 {evidence['rows']:,} 条记录，{evidence['folds']} 次交叉检验" if chinese
                else f"{evidence['rows']:,} records, {evidence['folds']}-fold validation")
    return render_report(output_dir, "importance", title, subtitle, f"{'数据来源：' if chinese else 'Source: '}{source}",
                         draw_bars(values, percent=True, winner=False), height=max(4.6, 2.6 + len(values) * .32))
