"""Read a CSV the way people export them, and note everything that was changed on the way in.

Only spelling is settled here: the encoding, the separator, how a number or date is written, and the words that stand for "no value".
Rows are never guessed or filled in. Repeated rows stay, and are only reported.
"""

import csv
import re
import unicodedata
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

PLACEHOLDERS = {
    "-", "--", "---", "—", "——", "/", "\\", "?", "？", ".", "n/a", "na", "nan", "null", "nil", "#n/a", "tbd", "unknown", "not available", "not applicable",
    "未知", "未填", "未填写", "没填", "不详", "不愿透露", "不愿意透露", "保密", "暂无", "无数据", "缺失", "空", "待定",
}
TOTAL_LABELS = {"合计", "总计", "总和", "小计", "汇总", "total", "grand total", "sum", "subtotal"}
UNITS = {"": 1, "元": 1, "圆": 1, "块": 1, "岁": 1, "件": 1, "个": 1, "次": 1, "人": 1, "天": 1, "小时": 1, "分": 1, "分钟": 1, "%": 1, "％": 1,
         "k": 1e3, "千": 1e3, "千元": 1e3, "万": 1e4, "万元": 1e4, "m": 1e6, "亿": 1e8, "亿元": 1e8}
WRITTEN_NUMBER = re.compile(
    r"(?P<open>\()?\s*(?P<sign>[+-])?\s*(?P<currency>[¥￥$€£]|rmb|cny|usd|eur|gbp)?\s*(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    rf"(?P<unit>{'|'.join(sorted(map(re.escape, filter(None, UNITS)), key=len, reverse=True))})?\s*(?P<close>\))?", re.I)
YEAR_FIRST = re.compile(r"(\d{4})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?(?:[T\s]+(\d{1,2}:\d{2}(?::\d{2})?).*)?")
COMPACT = re.compile(r"((?:19|20)\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])")
YEAR_LAST = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?:\s+(\d{1,2}:\d{2}(?::\d{2})?))?")
NAMED_MONTH = re.compile(r"(?:\d{1,2}[-\s]+[A-Za-z]{3,9}\.?|[A-Za-z]{3,9}\.?\s+\d{1,2}),?[-\s]+\d{4}")
LABEL_SUFFIXES = ("地区", "区", "省", "市", "部", "部门", "店", "类")
SENTINELS = {-1, -9, -99, -999, -9999, 99, 999, 9999, 99999, 999999}
MAX_LABELS = 200
ENOUGH = 0.95  # A column is read as numbers or dates when at least this share of its values can be read.


def read_csv_export(source: Path | BinaryIO) -> tuple[pd.DataFrame, list[str]]:
    """Return the table and a list of notes, in Chinese for the browser, on what was changed or looks odd."""
    data = source.read_bytes() if isinstance(source, Path) else source.read()
    notes = []
    text, encoding = decode(data)
    if encoding != "utf-8":
        notes.append(f"文件是 {encoding} 编码，已正确转换。")
    separator = find_separator(text)
    skipped = title_lines(text, separator)
    if skipped:
        notes.append(f"开头 {skipped} 行是标题，不是表头，已跳过。")
    layout = {"sep": separator, "skiprows": skipped}
    first = pd.read_csv(StringIO(text), nrows=2000, dtype="string", **layout)
    # "00123" is a code. As a number it would lose its zeros.
    codes = [name for name, values in first.items() if values.str.fullmatch(r"0\d+").any() and values.dropna().str.fullmatch(r"\d+").all()]
    frame = pd.read_csv(StringIO(text), dtype=dict.fromkeys(codes, str), low_memory=False, **layout)
    frame.columns = [str(name).strip() for name in frame.columns]
    frame = drop_empty(frame, notes)
    frame = drop_total(frame, notes)
    for name in frame.columns:
        frame[name] = settle_column(name, frame[name], notes)
    if repeated := int(frame.duplicated().sum()):
        notes.append(f"有 {repeated:,} 行和别的行完全一样，目前都保留着。")
    return frame, notes


def decode(data: bytes) -> tuple[str, str]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "UTF-16"
    for encoding, name in (("utf-8-sig", "utf-8"), ("gb18030", "GBK")):
        try:
            return data.decode(encoding), name
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1"), "Latin-1"


def first_rows(text: str, separator: str, count: int = 30) -> list[list[str]]:
    lines = StringIO(text, newline="")
    rows = []
    for row in csv.reader(lines, delimiter=separator):
        rows.append(row)
        if len(rows) == count:
            break
    return rows


def find_separator(text: str) -> str:
    """Choose the separator that splits the most rows into the same number of fields, and prefer the comma."""
    best, most = ",", 1
    for separator in ",;\t|":
        widths = Counter(len(row) for row in first_rows(text, separator) if any(row))
        width, rows = widths.most_common(1)[0] if widths else (1, 0)
        if width > most and rows >= 0.8 * sum(widths.values()):
            best, most = separator, width
    return best


def title_lines(text: str, separator: str) -> int:
    """Count the lines above the header. A title fills one or two cells, while the header fills nearly all."""
    rows = first_rows(text, separator)
    width = max((len(row) for row in rows), default=0)
    filled = [sum(bool(cell.strip()) for cell in row) for row in rows]
    if width < 3 or not filled or filled[0] > max(1, width // 3):
        return 0
    header = next((number for number, count in enumerate(filled[:10]) if count >= 0.8 * width), 0)
    # pandas drops blank lines itself only below skiprows, so the count covers every physical row above the header.
    return header if all(count <= max(1, width // 3) for count in filled[:header]) else 0


def drop_empty(frame: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    unnamed = [name for name in frame if name.startswith("Unnamed:") and frame[name].isna().all()]
    if unnamed:
        notes.append(f"去掉了 {len(unnamed)} 个没有名字也没有内容的列。")
        frame = frame.drop(columns=unnamed)
    blank = frame.isna().all(axis=1)
    if blank.any():
        notes.append(f"去掉了 {int(blank.sum()):,} 个空行。")
        frame = frame[~blank].reset_index(drop=True)
    return frame


def drop_total(frame: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Remove a total line at the end, because it would be counted as one more record."""
    if len(frame) < 3:
        return frame
    cells = [str(value).strip().casefold().rstrip(":：") for value in frame.iloc[-1].dropna()]
    if not cells or cells[0] not in TOTAL_LABELS:
        return frame
    notes.append(f"最后一行是「{frame.iloc[-1].dropna().iloc[0]}」，不是一条记录，已排除。")
    kept = frame.iloc[:-1].copy()
    for name in kept:
        # The label of the total line may be the only text in a column of numbers.
        if not is_numeric_dtype(kept[name]) and (numbers := pd.to_numeric(kept[name], errors="coerce")).notna().sum() == kept[name].notna().sum() > 0:
            kept[name] = numbers
    return kept


def settle_column(name: str, values: pd.Series, notes: list[str]) -> pd.Series:
    if is_bool_dtype(values):
        return values
    if is_numeric_dtype(values):
        return settle_numbers(name, values, notes)
    text = values.astype("string").map(lambda value: unicodedata.normalize("NFKC", value).strip() if any(mark in value for mark in ODD_SPACES) else value.strip(),
                                       na_action="ignore")
    plain = text.str.casefold()
    placeholder = plain.isin(PLACEHOLDERS) | plain.eq("")
    given = text[~placeholder & text.notna()]
    words = [word for word in text[placeholder & text.ne("")].dropna().unique()]
    missing = f"「{name}」里的{'、'.join(f'“{word}”' for word in words[:4])}当作没有填，共 {int((placeholder & text.ne('')).sum()):,} 处。" if words else ""

    if given.empty:
        return values
    if (dates := read_dates(name, given, notes)) is not None:
        settled = same_text(dates, values)
    elif (numbers := read_numbers(name, given, notes)) is not None:
        settled = settle_numbers(name, numbers.reindex(values.index), notes)
    else:
        settled = same_text(merge_spellings(name, given, notes), values)
    if missing:
        notes.append(missing)
    return settled


def same_text(settled: pd.Series, values: pd.Series) -> pd.Series:
    """Keep the way pandas stores text, so that an unchanged column stays exactly as it was read."""
    settled = settled.reindex(values.index)
    return settled.astype(object).where(settled.notna(), float("nan")).astype(values.dtype)


ODD_SPACES = "\u3000\xa0\uff01\uff0c\uff10\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19"


def settle_numbers(name: str, values: pd.Series, notes: list[str]) -> pd.Series:
    """Read whole dates such as 20240305, and blank out a value such as 999 that stands for "unknown"."""
    present = values.dropna()
    if present.empty:
        return values
    if is_integer_dtype(present) or present.mod(1).eq(0).all():
        whole = present.astype("int64")
        if whole.between(19000101, 20991231).all() and whole.astype("string").str.fullmatch(COMPACT).all():
            notes.append(f"「{name}」是 20240305 这样的日期，已按日期读取。")
            return pd.to_datetime(whole.astype("string"), format="%Y%m%d").dt.strftime("%Y-%m-%d").reindex(values.index)
        for sentinel in SENTINELS & {int(whole.max()), int(whole.min())}:
            rest, count = whole[whole != sentinel], int((whole == sentinel).sum())
            alone = sentinel > 3 * max(rest.quantile(.99), 1) and sentinel > 1.5 * rest.max() if sentinel > 0 else rest.min() >= 0
            if len(rest) and count >= 3 and count < 0.5 * len(whole) and rest.nunique() > 5 and alone:
                notes.append(f"「{name}」里的 {sentinel} 明显不是真实数值，当作没有填，共 {count:,} 处。")
                values = values.mask(values == sentinel)
    return values


def read_numbers(name: str, given: pd.Series, notes: list[str]) -> pd.Series | None:
    if given.str.fullmatch(r"0\d+").any():
        return None  # "00123" is a code.
    parsed = given.str.extract(WRITTEN_NUMBER.pattern, flags=re.I)[["open", "sign", "currency", "number", "unit", "close"]]
    parsed = parsed.where(given.str.fullmatch(WRITTEN_NUMBER.pattern, flags=re.I))
    readable = parsed["number"].notna()
    if readable.mean() < ENOUGH or readable.sum() < 2 and len(given) > 2:
        return None
    currencies = parsed["currency"].dropna().replace({"￥": "¥"}).unique()
    units = parsed["unit"].dropna().unique()
    if len(currencies) > 1 or "%" in units and parsed["unit"][readable].isna().any():
        return None  # Amounts in several currencies cannot be added up, and 20% next to 20 is unclear.
    scale = parsed["unit"].str.casefold().map(UNITS).fillna(1).astype(float)
    numbers = pd.to_numeric(parsed["number"].str.replace(",", "", regex=False), errors="coerce") * scale
    negative = parsed["sign"].eq("-").fillna(False).astype(bool) | (parsed["open"].notna() & parsed["close"].notna())
    numbers = numbers.mask(negative, -numbers)
    numbers = numbers.astype("float64")
    if not numbers.isna().any() and numbers.mod(1).eq(0).all():
        numbers = numbers.astype("int64")
    marks = [*currencies, *units] + (["千分位逗号"] if parsed["number"].str.contains(",").any() else [])
    if marks:
        notes.append(f"「{name}」的写法带有 {'、'.join(marks)}，已读成数字。")
    if odd := int((~readable).sum()):
        notes.append(f"「{name}」有 {odd:,} 处看不懂的写法，例如“{given[~readable].iloc[0]}”，当作没有填。")
    return numbers


def read_dates(name: str, given: pd.Series, notes: list[str]) -> pd.Series | None:
    """Write every date as 2024-03-05. Return None when the column holds something else."""
    parts = given.str.extract(rf"^{YEAR_FIRST.pattern}$")
    compact = given.str.extract(rf"^{COMPACT.pattern}$")
    last = given.str.extract(rf"^{YEAR_LAST.pattern}$")
    named = given.str.fullmatch(NAMED_MONTH.pattern).fillna(False).astype(bool)
    readable = parts[0].notna() | compact[0].notna() | last[0].notna() | named
    if readable.mean() < ENOUGH or compact[0].notna().all():
        return None
    ordered = given.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].*)?").fillna(False).astype(bool)
    if ordered.all():
        return given
    # An all-empty column loses its text type in pandas 2, so the type is set again.
    year, month, date, time = (parts[number].astype("string").fillna(other.astype("string"))
                               for number, other in enumerate((compact[0], compact[1], compact[2], last[3])))
    if last[0].notna().any():
        first, second = pd.to_numeric(last[0]), pd.to_numeric(last[1])
        if (first > 12).any() and (second > 12).any():
            return None
        day_first = bool((first > 12).any())
        if not day_first and not (second > 12).any():
            notes.append(f"「{name}」分不清是月/日还是日/月，所以没有转换成日期。")
            return None
        year, month, date = year.fillna(last[2]), month.fillna(last[1 if day_first else 0]), date.fillna(last[0 if day_first else 1])
    joined = year + "-" + month.str.zfill(2) + "-" + date.str.zfill(2)
    dates = pd.to_datetime(joined, format="%Y-%m-%d", errors="coerce")
    if named.any():
        dates = dates.fillna(pd.to_datetime(given[named], format="mixed", errors="coerce"))
    written = dates.dt.strftime("%Y-%m-%d")
    written = written.where(time.isna(), written + " " + time.str.zfill(5))
    styles = given[readable].str.replace(r"\d", "9", regex=True).str.replace(r"[A-Za-z]+", "Mon", regex=True).str.replace(r"9+", "9", regex=True).nunique()
    notes.append(f"「{name}」的日期{'有几种写法' if styles > 1 else '换了写法'}，已统一成 2024-03-05 这样。")
    if odd := int(written.isna().sum()):
        notes.append(f"「{name}」有 {odd:,} 处看不懂的日期，例如“{given[written.isna()].iloc[0]}”，当作没有填。")
    return written


def merge_spellings(name: str, given: pd.Series, notes: list[str]) -> pd.Series:
    """Give labels that differ only in case, spaces or a suffix such as 区 one spelling, the most common one."""
    counts = given.value_counts()
    if len(counts) > MAX_LABELS or len(counts) < 2:
        return given
    spelling = {}
    for label in counts.index:
        spelling.setdefault(re.sub(r"\s+", " ", unicodedata.normalize("NFKC", label)).casefold(), label)
    merged = {label: spelling[re.sub(r"\s+", " ", unicodedata.normalize("NFKC", label)).casefold()] for label in counts.index}
    labels = set(merged.values())
    for label in sorted(labels, key=len, reverse=True):
        base = next((label.removesuffix(suffix) for suffix in LABEL_SUFFIXES if label.endswith(suffix) and label.removesuffix(suffix) in labels), None)
        if base and len(base) >= 2:
            rare, common = sorted((label, base), key=lambda item: counts[item])
            if counts[rare] <= 0.3 * counts[common]:
                merged = {old: common if new == rare else new for old, new in merged.items()}
    changed = {old: new for old, new in merged.items() if old != new}
    if changed:
        shown = "、".join(f"“{old}”→“{new}”" for old, new in list(changed.items())[:4])
        notes.append(f"「{name}」里同一个名字有几种写法，已合并：{shown}{' 等' if len(changed) > 4 else ''}。")
    return given.replace(changed) if changed else given
