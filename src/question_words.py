"""Recognize the wording of a question: exclusions, orders, and the table's own labels."""

import re

from pandas.api.types import is_bool_dtype, is_numeric_dtype

EXCLUDE = re.compile(r"排除|不包括|不含|不在|不是|除了|不算|不计|不要|去掉|剔除|扣除|\b(?:exclud(?:e|ing)|not (?:in|from)|except(?: for)?|other than|apart from)\b", re.I)
QUESTION_WORDS = re.compile(
    r"哪(?:个|些|种|类|一)?|每(?:个|种|类)?|各(?:个|种|类)?|什么|谁|最(?:高|低|多|少|大|小|好|差)|更(?:高|低|多|少|好|差)|卖得?|表现"
    r"|\b(?:which|what|each|every|has|have|had|is|the|highest|lowest|most|least|best|worst|better|sells?|sold)\b|[?？]", re.I,
)
LOWEST_FIRST = re.compile(r"最低|最少|最小|最差|倒数|\b(?:lowest|smallest|least|fewest|minimum|worst|bottom)\b", re.I)
TEXT_ONLY = re.compile(
    r"只(?:要|用|给|输出)(?:纯)?(?:文字|文本|表格)|(?:不用|不要|无须|无需|不必|别)(?:画|生成|输出|做)?(?:图表|图)"
    r"|(?:\b(?:text|table) only\b|\b(?:no|without) (?:a )?(?:charts?|plots?|figures?)\b)", re.I,
)
MEASURE_WORDS = {
    "sum": re.compile(r"\b(?:sum|total)\b|总和|总量|总额|求和|合计|累计", re.I),
    "mean": re.compile(r"\b(?:average|avg|mean)\b|平均(?:值)?|均值", re.I),
    "median": re.compile(r"\bmedian\b|中位数", re.I),
    "std": re.compile(r"\b(?:standard deviation|std(?: dev)?)\b|标准差", re.I),
    "min": re.compile(r"\b(?:minimum|min|lowest(?: value)?)\b|最小(?:值)?|最低(?:值)?", re.I),
    "max": re.compile(r"\b(?:maximum|max|highest(?: value)?)\b|最大(?:值)?|最高(?:值)?", re.I),
}
SIMPLE_MEASURE_WORDS = re.compile(
    r"\bwhat['’]s\b|\b(?:what|is|the|of|for|across|over|all|overall|current|active|records?|rows?|table|data|dataset|"
    r"calculate|compute|find|give|me|please|show|report|how|much|many|in|are|was|were|there|remain|remaining|left)\b"
    r"|请|帮我|计算|统计|全部|所有|当前|合计|是|多少|求|算|的|全表|记录", re.I,
)
FILLER = re.compile(
    r"[\s\-_=.!?。的且与和及在中内为]+|以及|同时|只要|仅限|保留|字段|属于|条件|岗位|工作|职位|数据|记录|帮我|请|分析"
    r"|\b(?:and|of|for|in|jobs?|roles?|rows?|records?)\b", re.I,
)
MAX_SCHEMA_FIELDS = 40
MAX_CHOICES_PER_FIELD = 20
FIELD_SEPARATORS = re.compile(r"[_\s-]+")
FULLWIDTH_ASCII = {**{code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}, 0x3000: 0x20}


def field_pattern(columns) -> str:
    variants = (r"[_\s-]+".join(map(re.escape, FIELD_SEPARATORS.split(name.translate(FULLWIDTH_ASCII))))
                for name in sorted(columns, key=len, reverse=True))
    return "|".join(dict.fromkeys(variants)) or r"(?!)"


def observed_labels(frame) -> dict[str, list[tuple[str, str]]]:
    """Index the text labels of low-cardinality columns by their case-insensitive spelling."""
    labels = {}
    for name, series in frame.items():
        if is_numeric_dtype(series) and not is_bool_dtype(series):
            continue
        values = series.dropna().unique()
        if len(values) > 200:
            continue
        for value in values:
            if label := str(value).strip():
                labels.setdefault(label.casefold(), []).append((name, label))
    return {term: list(dict.fromkeys(candidates)) for term, candidates in labels.items()}


def restricts_rows(phrase, label, frame) -> bool:
    """Reject a model's label for wording that only names the fields and the calculation."""
    if label.casefold() in phrase.casefold():
        return True
    rest = re.sub(field_pattern(frame.columns), "", phrase.translate(FULLWIDTH_ASCII), flags=re.I)
    for pattern in (*MEASURE_WORDS.values(), QUESTION_WORDS, SIMPLE_MEASURE_WORDS, FILLER):
        rest = pattern.sub("", rest)
    return bool(re.search(r"\w", rest))
