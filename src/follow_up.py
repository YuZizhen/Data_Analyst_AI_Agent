"""Relate a question to the previous answer: which records it means, and what it changes."""

import re
from dataclasses import dataclass, field, replace

import pandas as pd
from langchain.messages import AIMessage

from src.column_meanings import meaning_of, plain_meaning
from src.plan_executor import describe_metric, is_chinese, run_plan, share_filters
from src.query_plan import LABEL_OPERATORS, NUMERAL, STATED_METHODS, Filter, Part, QueryPlan, is_number_column, make_plan, mentioned_labels
from src.question_words import EXCLUDE, LOWEST_FIRST
from src.tools.dataset import date_values

FOLLOW_UP = re.compile(
    r"^(?:那|再|还有|换成|改成|确认)|呢[?？]?$|刚才|上面|上一|上轮|之前|这些|那些|这批|其中|它|继续|同样"
    r"|\b(?:those|these|that|them|it|previous|above|same|instead|again)\b|^(?:and|what about|how about|only|now)\b", re.I,
)
EVERYTHING = re.compile(
    r"(?<!占)(?<!占了)(?:全部|所有|整体|总体|整张表|全表|全公司|不限|不分|不管)|\boverall\b|\beveryone\b|\ball (?:the )?(?:records|rows|people|data)\b|\bwhole table\b", re.I)
SAME_RECORDS = re.compile(
    r"(?:在)?(?:(?:这|那)(?:些|批)(?:人|记录|数据|行|员工|客户|顾客|会员|学生|订单)?|(?:刚才|上面)(?:的)?(?:那些|这些)?(?:人|记录|数据)?|其中|他们|她们|它们)(?:里面?|当中|之?中)?的?"
    r"|\b(?:of|among|for|in) (?:those|these|them)(?: (?:records|rows|people))?\b|\b(?:their|those|these|them|they)\b", re.I)
PREFIX = re.compile(r"^(?:(?:那么?(?![么个些里边家种位多])|再(?:看看?|算算?)?|还有|换成|改成|只看|只算|看看)[\s,，]*|(?:and|what about|how about|only|just)\s+)+", re.I)
SUFFIX = re.compile(r"(?:的?(?:情况)?呢|怎么样|如何)$")
LABEL_REMAINDER = re.compile(r"(?:人|员工|客户|顾客|会员|记录|数据|的|性|地区|区|店|市|组|类|班|部门|那边|方面|和|与|跟|、|,|，|\s|and|the|in|for|or|one|ones|only)*", re.I)
STATISTICS = {
    "mean": r"平均(?:值|数|水平)?|均值|average|mean", "median": r"中位数|median", "sum": r"总和|合计|总数|总量|total|sum",
    "max": r"最大值|最高值|maximum|max", "min": r"最小值|最低值|minimum|min", "std": r"标准差|standard deviation",
}
EXTREME = re.compile(r"(?:的|哪[个家种位]\S{0,3}?)?最(?P<side>高|多|大|贵|长|低|少|小|便宜|短|差)的?(?:是)?(?:哪[个家种位]?\S{0,4}|谁)?|(?:the )?(?P<english>highest|most|largest|lowest|fewest|least|smallest)(?: one)?", re.I)
LOW_SIDES = {"低", "少", "小", "便宜", "短", "差", "lowest", "fewest", "least", "smallest"}
GROUPING = re.compile(r"(?:(?:按|分|每个?|各个?|不同)(?P<column>.+?)(?:分组|分开|来分|分|看|统计|算)*(?:一下|看看?)?|(?:by|per) (?P<english>.+))", re.I)
NEW_LIMIT = re.compile(
    r"月|季度|年|周|\bQ[1-4]\b|\d{4}|以上|以下|超过|低于|高于|大于|小于|不到|至少|最多"
    r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|december|over|under|above|below|at least|at most)\b", re.I)
ONLY = re.compile(r"^(?:那)?(?:只看|只算|(?:and )?(?:only|just)\b)", re.I)
TIMES = {"year": r"年份?|years?|annually", "quarter": r"季度?|quarters?", "month": r"月份?|months?", "week": r"周|星期|weeks?", "day": r"[天日]|days?|date"}
COMPARED = re.compile(r"(?:比|(?:跟|和|与)(?=.+比))(?P<other>.+?)(?:相?比)?(?:的时候)?(?:多|少|高|低|增长|涨|差)(?:了|出)?(?:多少|几)?|(?:compared (?:to|with)|(?:how much )?(?:more|less|higher|lower) than|vs\.?) (?P<english>.+)", re.I)
PLACE = re.compile(r"(?:那里|那边|它)(?!们)的?|\b(?:it|its|there)\b", re.I)
AGAIN = re.compile(r"(?:重新|重|再)?(?:算|来|跑|试|做|看)(?:上?一?)?[次遍]?|(?:重新|重)(?:算|来|跑)(?:[一1][次遍下])?|(?:run|do|try|calculate) (?:it|that) again|again", re.I)
PLACES = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
LATER_PLACE = re.compile(r"(?:排)?第(?P<place>\d{1,2}|[一二三四五六七八九十])(?:名|位|高|多|大|的)*(?:是|呢)?(?:哪[个家种位]\S{0,3}|谁|什么)?|(?:the )?(?P<english>second|third|fourth|fifth)(?: (?:one|place|highest|largest|most))?", re.I)
WHICH_ONE = re.compile(r"哪|谁|\bwh(?:ich|o)\b", re.I)
SHOW_RECORDS = re.compile(r"(?:给我|帮我|让我|我想)?(?:看看?|列出来?|列一下|显示|展示|预览|看一下)(?:都?是?(?:哪些|什么))?|(?:show|list|see|display)(?: me)?|有哪些|(?:都)?是哪些", re.I)


@dataclass(frozen=True)
class Context:
    """What the previous answer was about."""

    filters: list[Filter] = field(default_factory=list)
    plan: QueryPlan | None = None
    winner: Filter | None = None  # The single group that the previous answer named, such as the highest region.
    kept: bool = False  # The user already said that the questions stay within these filters.

    def dump(self) -> dict:
        return {"filters": [item.model_dump() for item in self.filters], "plan": self.plan.model_dump() if self.plan else None,
                "winner": self.winner.model_dump() if self.winner else None, "kept": self.kept}


@dataclass(frozen=True)
class Reading:
    """How a question relates to the previous answer.

    scope is "keep" when it continues with the same records, "wide" when it asks for every record, and "open" when it does not say.
    """

    text: str
    context: Context
    scope: str = "open"
    plan: QueryPlan | None = None
    complete: bool = False  # The plan already holds the earlier conditions that still count.
    shortened: bool = False  # It only names what changes, as in "那平均工资呢".
    place: int = 0  # "第二名呢" asks for this place of the previous ranking.
    chart: str = ""  # The form of the chart that the question asks for.


def context_after(plan: QueryPlan, result: dict | None, frame: pd.DataFrame, *, kept: bool) -> Context:
    filters = [*plan.scope, *(plan.filters if plan.task != "prediction" else [])]  # The facts of one estimate do not limit the records.
    if plan.compute == "share" and len(plan.parts) == 1:
        filters.append(label_filter(plan.parts[0].column, plan.parts[0].value))
    winner = None
    if (result and result["kind"] == "table" and plan.order != "none" and len(result["table"]) == 1 and plan.time_grain == "none" and not plan.split_by
            and not is_number_column(frame[plan.group_by])):
        winner = label_filter(plan.group_by, next(iter(result["table"])))
    return Context(filters, plan, winner, kept and bool(plan.scope))


def label_filter(column: str, value: str) -> Filter:
    return Filter(phrase=value, column=column, operator="equals", values=[value])


def previous_context(earlier: list) -> Context:
    """Read the context that the previous answer left."""
    stored = earlier[-1].response_metadata.get("plan_context") if earlier and isinstance(earlier[-1], AIMessage) else None
    if not stored:
        return Context()
    return Context([Filter(**item) for item in stored["filters"]], QueryPlan(**stored["plan"]) if stored["plan"] else None,
                   Filter(**stored["winner"]) if stored["winner"] else None, stored["kept"])


def read_question(question: str, context: Context, frame: pd.DataFrame, model) -> Reading | None:
    """Relate a question to the previous answer. Return None when it names nothing to calculate, as in "那呢"."""
    text = question.strip().rstrip("?？。.!！ ")
    if context.plan is None and not context.filters:
        return Reading(question, Context())
    scope = "open"
    if context.plan and AGAIN.fullmatch(text):
        return Reading(text, context, "keep", context.plan, complete=True)
    if SAME_RECORDS.search(text):
        text, scope = tidy(SAME_RECORDS.sub(" ", text)), "keep"
    elif EVERYTHING.search(text):
        return Reading(PREFIX.sub("", text) if not SUFFIX.search(text) else question, context, "wide")
    elif context.winner and (pronoun := winner_reference(context.winner.column).search(text)):
        text, scope = tidy(text[:pronoun.start()] + " " + text[pronoun.end():]), "keep"
        context = replace(context, filters=[*context.filters, context.winner], winner=None)
    elif context.filters and (pronoun := PLACE.match(text)):
        text, scope = tidy(text[pronoun.end():]), "keep"
    short = tidy(SUFFIX.sub("", PREFIX.sub("", text)))
    shortened = short != tidy(text)
    if not short:
        return None
    if context.plan and (changed := changed_plan(short, context, frame, model if shortened else None)):
        return replace(changed, scope="keep") if scope == "keep" else changed
    if scope == "keep" and SHOW_RECORDS.fullmatch(short):
        listed = QueryPlan(understanding=question, task="list_rows", scope=context.filters)
        return Reading(short, context, "keep", listed, complete=True)
    if FOLLOW_UP.search(short):
        return Reading(question, context, scope)
    if ONLY.match(text) and context.plan and context.plan.task == "aggregate" and context.plan.compute == "none" and not context.plan.split_by and context.plan.time_grain == "none":
        # "only women" keeps what was measured, although no label is called women.
        chinese = is_chinese(short, frame)
        metric = describe_metric(context.plan, chinese).replace("「", "").replace("」", "")
        grouped = context.plan.group_by
        if chinese:
            return Reading(f"{short}每个{grouped}的{metric}是多少" if grouped else f"{short}的{metric}是多少", context, "keep")
        return Reading(f"{metric} for {short}" + (f" by {grouped}" if grouped else ""), context, "keep")
    if shortened:
        # "那平均工资" is no complete question, and a small model reads it better as one.
        return Reading(short if re.search(r"多少|哪|几|什么|谁|[a-z]", short, re.I) else f"{short}是多少", context, "keep", shortened=True)
    return Reading(short if scope == "keep" else question, context, scope)


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ,，、")
    return re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", text).removeprefix("的")


def winner_reference(column: str) -> re.Pattern:
    return re.compile(rf"它的?|(?:那里|那边)的?|(?:这|那|该)(?:个|家|种|位|门|座)?(?:{re.escape(column)}|地区|区|部门|国家|城市|产品|门?店|渠道|班级?|科目|人)的?"
                      rf"|\b(?:it|its|there|that one|that {re.escape(column)})\b", re.I)


def changed_plan(text: str, context: Context, frame: pd.DataFrame, model) -> Reading | None:
    """Apply a follow-up that only names a label, a statistic, an order or a grouping to the previous plan."""
    previous = context.plan
    if previous.task not in {"aggregate", "list_rows"} or previous.compute == "difference":
        return None

    def same_records(**changes):
        return Reading(text, context, "keep", previous.model_copy(deep=True, update=changes), complete=True)

    bare = re.sub(r"(?:是多少|是什么)$", "", text)
    simple = previous.task == "aggregate" and previous.compute == "none"
    for method, pattern in STATISTICS.items():
        if simple and previous.value_column and re.fullmatch(rf"(?:的|the )?(?:{pattern})", bare, re.I):
            return same_records(method=method)
    if simple and previous.group_by and previous.time_grain == "none" and (place := LATER_PLACE.fullmatch(bare)):
        wanted = place["place"] or place["english"].casefold()
        place = PLACES.get(wanted) or max(int(wanted), 1)
        return replace(same_records(limit=place, order="highest_first" if previous.order == "none" else previous.order), place=place)
    if simple and (extreme := EXTREME.fullmatch(bare)):
        low = (extreme["side"] or extreme["english"]).casefold() in LOW_SIDES
        if previous.group_by:
            return same_records(order="lowest_first" if low else "highest_first", limit=1 if WHICH_ONE.search(text) else previous.limit or 1)
        return same_records(method="min" if low else "max") if previous.value_column else None
    if previous.task == "aggregate" and (grouping := GROUPING.fullmatch(text)):
        named = (grouping["column"] or grouping["english"]).strip().casefold()
        column = next((name for name in frame if name.casefold() == named), None)
        column = column or next((name for name in frame if named and named in {plain_meaning(meaning_of(frame, name, language)).casefold() for language in (True, False)}), None)
        if column and not is_number_column(frame[column]) and date_values(frame[column]) is None and not previous.parts:
            return same_records(group_by=column, split_by=None, time_grain="none")
        dates = [name for name in frame if date_values(frame[name]) is not None]
        grain = next((grain for grain, words in TIMES.items() if re.fullmatch(words, named, re.I)), None)
        if simple and grain and len(dates) == 1:
            return same_records(group_by=dates[0], split_by=None, time_grain=grain, order="none", limit=None)
        if simple and len(named) <= 20 and not re.search(r"的|多少|几|哪|平均|总|看|算|最|how|what|which|average|total|highest|lowest", named, re.I):
            chinese = is_chinese(text, frame)
            metric = describe_metric(previous, chinese).replace("「", "").replace("」", "")
            return Reading(f"按{named}分组，{metric}是多少" if chinese else f"{metric} by {named}", context, "keep")
    if simple and not previous.group_by and (compared := COMPARED.fullmatch(text)) and (plan := compared_plan((compared["other"] or compared["english"]).strip(), previous, frame)):
        return Reading(text, context, "keep", plan, complete=True)
    if named := named_labels(text, frame):
        return with_filters(text, [Filter(phrase=" ".join(values), column=column, operator="in" if len(values) > 1 else "equals", values=values)
                                   for column, values in named.items()], context)
    if model is not None and (NEW_LIMIT.search(text) or EXCLUDE.search(text) or NUMERAL.fullmatch(text)) and not any(
            pattern.search(text) for pattern in STATED_METHODS.values()) and not re.search(r"多少|几|哪|平均|how|what|which", text, re.I):
        return with_filters(text, limits_in(text, context, frame, model), context)
    return None


def compared_plan(other: str, previous: QueryPlan, frame: pd.DataFrame) -> QueryPlan | None:
    """Compare the previous result with another year or another label of the same column."""
    conditions = [*previous.filters, *previous.scope]
    for item in conditions:
        if len(item.values) != 1:
            continue
        if item.operator == "in_period":
            year = re.fullmatch(r"(?:in )?(\d{4})\s*年?", other)
            before = re.fullmatch(r"(?:前一年|上一年|去年)(?:同期)?|(?:the )?(?:previous year|year before)", other, re.I)
            value = year[1] + item.values[0][4:] if year else f"{int(item.values[0][:4]) - 1}{item.values[0][4:]}" if before else None
        else:
            value = named_labels(other, frame).get(item.column, [None])[0] if item.operator == "equals" else None
        if value and value != item.values[0]:
            parts = [Part(column=item.column, value=text) for text in (item.values[0], value)]
            return previous.model_copy(deep=True, update={"compute": "difference", "parts": parts,
                                                          **{name: [kept for kept in getattr(previous, name) if kept is not item] for name in ("filters", "scope")}})
    return None


def named_labels(text: str, frame: pd.DataFrame) -> dict[str, list[str]]:
    """Return the labels by column when the text names nothing else."""
    if EXCLUDE.search(text) or LOWEST_FIRST.search(text):
        return {}
    named, rest = {}, text.casefold()
    for candidates in mentioned_labels(text, frame):
        candidates = [candidate for candidate in candidates if not is_number_column(frame[candidate[0]])]
        if len(candidates) != 1:
            return {}
        column, label = candidates[0]
        named.setdefault(column, []).append(label)
        rest = rest.replace(label.casefold(), " ", 1)
    return named if named and LABEL_REMAINDER.fullmatch(rest) else {}


def limits_in(text: str, context: Context, frame: pd.DataFrame, model) -> list[Filter]:
    """Let the model read a period or number range on its own, as the restriction of a plain count."""
    ranges = [item.column for item in context.filters if item.operator not in LABEL_OPERATORS | {"in_period"}]
    subject = ranges[0] if len(ranges) == 1 and not any(name.casefold() in text.casefold() for name in frame) and not re.search(r"月|季度|年|周", text) else ""
    chinese = bool(re.search(r"[\u3400-\u9fff]", text))
    outcome = make_plan(f"{subject}{text}的记录有多少条" if chinese else f"How many records have {subject} {text}?".replace("  ", " "), frame, model)
    return outcome["plan"].filters if outcome["ready"] else []


def with_filters(text: str, filters: list[Filter], context: Context) -> Reading | None:
    """Put new filters in the place of the previous ones on the same columns."""
    if not filters:
        return None
    plan = context.plan.model_copy(deep=True)
    added = []
    for item in filters:
        if any(old.column == item.column for old in plan.filters):
            plan.filters = [old for old in plan.filters if old.column != item.column] + [item]
        elif any(old.column == item.column for old in plan.scope):
            plan.scope = [old for old in plan.scope if old.column != item.column] + [item]
        elif len(plan.parts) == 1 and plan.parts[0].column == item.column and item.operator == "equals":
            plan.parts[0].value = item.values[0]
        elif plan.parts:
            return None
        else:
            if plan.split_by == item.column:
                plan.split_by, plan.within = None, False
            elif plan.group_by == item.column and plan.split_by:
                plan.group_by, plan.split_by, plan.within = plan.split_by, None, False
            elif plan.group_by == item.column:
                plan.group_by, plan.time_grain, plan.order, plan.limit = None, "none", "none", None
            added.append(item)
    if not added:
        return Reading(text, context, "keep", plan, complete=True)
    if plan.compute == "share":
        return None
    # "那女性呢" after a question about one country leaves open whether the country still counts.
    earlier = [item for item in [*plan.scope, *plan.filters] if item.column not in {new.column for new in filters}]
    changed = [item for item in [*plan.scope, *plan.filters] if item.column in {new.column for new in filters}]
    plan.scope, plan.filters = [], [*changed, *added]
    return Reading(text, replace(context, filters=earlier, kept=context.kept), "open", plan)


def settle_scope(plan: QueryPlan, reading: Reading, frame: pd.DataFrame) -> tuple[QueryPlan | None, QueryPlan | None]:
    """Decide which records a plan covers. Return the plan and its alternative, or no plan when the user has to choose.

    When the user has to choose, the second value is the plan that stays within the previous filters.
    """
    if reading.complete:
        return plan, without_scope(plan)
    used = {item.column for item in [*plan.filters, *plan.parts]} | {plan.group_by}
    carried = [item for item in reading.context.filters if item.column not in used]
    if not carried or reading.scope == "wide":
        return plan, None
    kept = plan.model_copy(deep=True, update={"scope": carried})
    rows = rows_used(kept, frame)
    # "那女性的平均工资呢" adds a condition of its own, so it may or may not leave the earlier one.
    adds_condition = reading.shortened and plan.filters and len(carried) == len(reading.context.filters)
    if reading.scope == "keep" and not adds_condition or reading.context.kept:
        return kept, plan
    if not rows or rows == rows_used(plan, frame):
        return plan, None
    if len(carried) < len(reading.context.filters):
        return plan, kept  # It names its own value for an earlier condition, so it stands on its own.
    return None, kept


def without_scope(plan: QueryPlan) -> QueryPlan | None:
    return plan.model_copy(deep=True, update={"scope": []}) if plan.scope else None


def rows_used(plan: QueryPlan, frame: pd.DataFrame) -> int:
    try:
        return run_plan(plan, frame).get("used", 0)
    except (KeyError, TypeError, ValueError):
        return 0


def scope_filters(plan: QueryPlan) -> list[Filter]:
    return [*plan.scope, *share_filters(plan)[0]]
