"""Settle the parts of a question that the table's own dates, codes and numbers decide better than a small model."""

import re
from datetime import date

import pandas as pd

from src.column_meanings import code_labels, meaning_of, plain_meaning
from src.query_plan import RECORD_ID, STATUS_NAME, Filter, Part, QueryPlan, code_columns, is_number_column
from src.tools.dataset import date_values, finite_numbers

YEARS = {"前年": -2, "去年": -1, "上年": -1, "今年": 0, "本年": 0, "last year": -1, "this year": 0}
MONTHS = {"上个月": -1, "上月": -1, "这个月": 0, "本月": 0, "last month": -1, "this month": 0}
RELATIVE = re.compile("|".join([*YEARS, *MONTHS]), re.I)
ANOMALY = re.compile(r"不正常|不合理|异常|离谱|离群|\b(?:outliers?|abnormal|unusual|anomal(?:y|ies|ous))\b", re.I)
RATE_QUESTION = re.compile(r"(?:总的?|整体的?)?(?P<stem>[\u3400-\u9fff]{2,4}?)率(?:是|有)?(?:多少|多高|怎么样|如何)?", re.I)
REPEAT = re.compile(
    r"(?:有(?:多少|几个?))?(?:买|购买|下单|来|出现|就诊|到店|消费|光顾)?(?:了|过)?(?:(?:不止|超过)(?:一|1)次|多次|(?P<times>\d+|[两三四五])次(?:及|或)?以上)(?:购买|下单|消费)?(?:了|过)?的?(?P<who>客户|用户|顾客|会员|病人|患者|人)"
    r"(?:一共|总共)?(?:有)?(?:多少|几)?(?:个|人|位)?|(?:有(?:多少|几个?))?(?P<regular>回头客)(?:有)?(?:多少|几)?(?:个|人|位)?|(?P<rate>复购率)(?:是)?(?:多少|多高|怎么样)?"
    r"|how many (?P<english>customers|clients|users|patients) (?:bought|ordered|came|visited|purchased) more than once", re.I)
PERSON = re.compile(r"客户|用户|顾客|会员|姓名|病人|患者|买家|\b(?:customers?|clients?|users?|patients?|buyers?|members?|name)\b", re.I)


def period_choices(question: str, frame: pd.DataFrame, today: date | None = None) -> tuple[str, list[tuple[str, list[list[str]]]]]:
    """Replace words such as 去年 by a real period. Offer periods from the data when the data does not reach that far.

    Return the question, and the options that the user should pick from: each has a label and the replacements it stands for.
    """
    words = list(dict.fromkeys(match[0] for match in RELATIVE.finditer(question)))
    dates = [found for _, values in frame.items() if (found := date_values(values)) is not None]
    if not words or not dates or len({word.casefold() in YEARS for word in words}) > 1:
        return question, []
    code = "Y" if words[0].casefold() in YEARS else "M"
    offsets = {word: (YEARS if code == "Y" else MONTHS)[word.casefold()] for word in words}
    first, last = (pd.Period(limit, code) for limit in (min(found.min() for found in dates), max(found.max() for found in dates)))
    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    form = {"Y": "%Y年" if chinese else "%Y", "M": "%Y年%m月" if chinese else "%Y-%m"}[code]

    def replacements(anchor):
        return [[word, (anchor + offset).strftime(form)] for word, offset in offsets.items()]

    now = pd.Period(today or date.today(), code)
    if all(first <= now + offset <= last for offset in offsets.values()):
        for word, period in replacements(now):
            question = question.replace(word, period)
        return question, []
    # The newest period in the data may be meant by any of the words, or stand for the current one.
    anchors = [last - offset for offset in ({0, min(offsets.values())} if len(offsets) == 1 else {0})]
    anchors += [last - 1] if len(offsets) == 1 and set(offsets.values()) == {0} else []
    options = []
    for anchor in sorted(set(anchors), reverse=True):
        if all(first <= anchor + offset <= last for offset in offsets.values()):
            pairs = replacements(anchor)
            options.append(("，".join(f"{word}按 {period} 算" for word, period in pairs) if chinese else ", ".join(f"{word} means {period}" for word, period in pairs), pairs))
    return question, options


def rate_plan(question: str, frame: pd.DataFrame) -> QueryPlan | str | None:
    """Read 取消率 as the share of the records marked 已取消.

    Return the rate itself when only the user can say which status code it is about, and None when this is another kind of rate.
    """
    asked = RATE_QUESTION.fullmatch(re.sub(r"[\s?？。.!！]+$", "", question.strip()))
    if not asked or any(f"{asked['stem']}率" in f"{name}{meaning_of(frame, name, True)}" for name in frame):
        return None
    stem, codes = asked["stem"], code_columns(frame)
    states = {name: values for name, values in codes.items() if STATUS_NAME.search(f"{name} {meaning_of(frame, name, True)} {meaning_of(frame, name, False)}")}
    found = [(name, str(code)) for name in states for code, label in code_labels(frame, name).items() if stem in label and not re.search(r"[未不没]", label)]
    for name, values in frame.items():
        if not is_number_column(values) and date_values(values) is None and values.nunique() <= 20:
            found += [(name, label) for label in values.dropna().astype("string").str.strip().unique() if label in {stem, f"已{stem}", f"{stem}了"}]
    if len(found) == 1:
        column, value = found[0]
        return QueryPlan(subject=f"{stem}率", understanding=question, task="aggregate", method="count", compute="share", parts=[Part(column=column, value=value)])
    return f"{stem}率" if not found and len(states) == 1 else None


def repeat_plan(question: str, frame: pd.DataFrame) -> QueryPlan | None:
    """Count the customers that appear in several records."""
    asked = REPEAT.fullmatch(re.sub(r"[\s?？。.!！]+$", "", question.strip()))
    if not asked:
        return None
    names = [name for name, values in frame.items() if PERSON.search(f"{name} {plain_meaning(meaning_of(frame, name, True))} {meaning_of(frame, name, False)}")
             and not is_number_column(values) and 1 < values.nunique() < values.notna().sum()]
    if len(names) != 1:
        return None
    times = {"两": 2, "三": 3, "四": 4, "五": 5}.get(asked["times"]) or int(asked["times"] or 2)
    return QueryPlan(subject=names[0], understanding=question, task="aggregate", method="count_distinct", value_column=names[0], times=times)


def main_measure(frame: pd.DataFrame, question: str = "") -> str | None:
    """Return the numeric column that the question names, or the one that varies most."""
    codes = code_columns(frame)
    numbers = [name for name, values in frame.items() if is_number_column(values) and date_values(values) is None and name not in codes
               and not RECORD_ID.search(f"{name} {meaning_of(frame, name, True)}")]
    asked = question.casefold()
    named = [name for name in numbers if any(text and text.casefold() in asked for text in (
        name, plain_meaning(meaning_of(frame, name, True)), plain_meaning(meaning_of(frame, name, False))))]
    return named[0] if named else max(numbers, key=lambda name: finite_numbers(frame[name]).nunique(), default=None)


def unusual_values(question: str, frame: pd.DataFrame) -> tuple[QueryPlan | None, str, float, float, int, int] | None:
    """Find values far outside the middle half of a column. Return a plan that lists them, the column, both limits and both counts."""
    word = ANOMALY.search(question)
    column = main_measure(frame, question) if word else None
    if column is None:
        return None
    values = finite_numbers(frame[column]).dropna().astype(float)
    if len(values) < 20:
        return None
    low, high = values.quantile(.25), values.quantile(.75)
    lower, upper = round(low - 1.5 * (high - low), 2), round(high + 1.5 * (high - low), 2)
    below, above = int((values < lower).sum()), int((values > upper).sum())
    if not below and not above:
        return None, column, lower, upper, 0, 0
    side = ("greater_than", upper, "highest_first") if above >= below else ("less_than", lower, "lowest_first")
    plan = QueryPlan(subject=column, understanding=question, task="list_rows", value_column=column, order=side[2], limit=10,
                     filters=[Filter(phrase=word[0], column=column, operator=side[0], values=[f"{side[1]:.10g}"])])
    return plan, column, lower, upper, below, above
