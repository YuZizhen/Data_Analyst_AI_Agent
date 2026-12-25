"""Work out what abbreviated or very long column names stand for, so that a question about 金额 finds the column amt."""

import hashlib
import re

import pandas as pd
from pydantic import BaseModel, Field

# Short words that are not abbreviations.
PLAIN_WORDS = {
    "id", "age", "sex", "day", "week", "month", "year", "date", "time", "hour", "name", "city", "town", "area", "zone", "type", "kind", "size", "unit",
    "code", "rate", "cost", "sale", "sales", "sold", "paid", "fee", "fees", "tax", "sum", "note", "goal", "rank", "role", "team", "user", "room",
    "shop", "store", "item", "order", "price", "total", "grade", "score", "class", "floor", "block", "lease", "model", "brand", "color", "count",
    "days", "of", "in", "on", "per", "no", "is", "to", "and", "sqm", "flat", "state", "stage", "level", "group", "start", "end",
    "bank", "born", "card", "cash", "club", "debt", "farm", "firm", "first", "flat", "form", "full", "half", "high", "land", "last", "left", "length",
    "link", "list", "long", "loss", "low", "max", "min", "month", "months", "new", "next", "old", "park", "part", "plan", "rent", "shift", "strength",
    "task", "test", "text", "top", "url", "work", "birth", "north", "south", "east", "west", "by", "or", "at", "job", "car", "bus", "pay", "net", "tip",
    "night", "nights", "check", "kg", "cm", "km", "usd", "hr", "gdp",
}
MAX_NAME_LENGTH = 12
MAX_COLUMNS = 40
CODE_LABEL = re.compile(r"(?<!\d)(\d{1,3})\s*[=＝:：]\s*([^，,；;、=＝\d]+)")
MEANINGS: dict[tuple, dict[str, dict[str, str]]] = {}


class Meaning(BaseModel):
    column: str
    zh: str = Field(description="What the column holds, in Chinese, 2 to 6 characters.")
    en: str = Field(description="What the column holds, in English, 1 to 3 words.")


class Meanings(BaseModel):
    columns: list[Meaning]


PROMPT = """These are the columns of one table. Say what each column holds, in Chinese and in English.
Names may be abbreviated English (amt is 金额 / amount), initials of Chinese pinyin (xm is 姓名 / name), or whole questions of a survey.
Use the example values as evidence. Copy every column name exactly. When a name stays unclear, describe its values instead of guessing.

Columns:
"""


def is_unclear(name: str) -> bool:
    if re.search(r"[\u3400-\u9fff]", name):
        return len(name) > MAX_NAME_LENGTH
    words = re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).casefold())
    return any(word not in PLAIN_WORDS and looks_short(word) for word in words)


def looks_short(word: str) -> bool:
    vowels = sum(letter in "aeiou" for letter in word)
    return len(word) <= 3 or len(word) == 4 and vowels <= 1 or vowels <= .25 * len(word)


def short(meaning: str) -> str:
    """Drop what a small model adds in brackets, such as the example values."""
    return re.sub(r"\s*[(（].*", "", meaning.strip()) or meaning.strip()


def signature(frame: pd.DataFrame) -> tuple:
    """Tell tables apart by their first records too, since the same export of another shop may use other codes."""
    first = hashlib.sha256(frame.head(200).to_csv(index=False).encode("utf-8", "replace")).hexdigest()
    return len(frame), first, *((name, str(values.dtype)) for name, values in frame.items())


def learn_meanings(frame: pd.DataFrame, model) -> dict[str, dict[str, str]]:
    """Ask the model once per table, and only when some names need it. A failed answer leaves the names as they are."""
    if "meanings" in frame.attrs:
        return frame.attrs["meanings"]
    names = list(frame.columns[:MAX_COLUMNS])
    unclear = [name for name in names if is_unclear(name)]
    meanings = MEANINGS.get(signature(frame), {})
    if unclear and not meanings:
        lines = [f"- {name}: {', '.join(str(value)[:20] for value in frame[name].dropna().drop_duplicates().head(4))}" for name in names]
        try:
            answer = model.with_structured_output(Meanings).invoke(PROMPT + "\n".join(lines))
            found = {item.column.strip(): {"zh": short(item.zh), "en": short(item.en)} for item in answer.columns}
        except (AttributeError, ValueError):
            found = {}
        meanings = {name: found[name] for name in unclear if name in found and found[name]["zh"] and found[name]["en"]}
    remember_meanings(frame, meanings)
    return meanings


def recall_meanings(frame: pd.DataFrame) -> None:
    """A table that was loaded again keeps what was already learned about it."""
    if "meanings" not in frame.attrs and (known := MEANINGS.get(signature(frame))):
        frame.attrs["meanings"] = known


def remember_meanings(frame: pd.DataFrame, meanings: dict[str, dict[str, str]]) -> None:
    frame.attrs["meanings"] = meanings
    if meanings:
        MEANINGS[signature(frame)] = meanings


def meaning_of(frame: pd.DataFrame, name: str, chinese: bool) -> str:
    return frame.attrs.get("meanings", {}).get(name, {}).get("zh" if chinese else "en", "")


def code_labels(frame: pd.DataFrame, name: str) -> dict[int, str]:
    """Read what codes stand for from the meaning of a column, such as "状态，0=已取消，1=已完成"."""
    return {int(code): label.strip() for code, label in CODE_LABEL.findall(meaning_of(frame, name, True))}


def learn_code(frame: pd.DataFrame, name: str, code: int, label: str) -> None:
    """Keep the code that the user picked, so that the same question is not asked twice."""
    known = {**code_labels(frame, name), code: label}
    listed = "，".join(f"{number}={text}" for number, text in sorted(known.items()))
    before = frame.attrs.get("meanings", {})
    texts = {language: f"{plain_meaning(before.get(name, {}).get(language, name))}，{listed}" for language in ("zh", "en")}
    remember_meanings(frame, {**before, name: texts})


def plain_meaning(meaning: str) -> str:
    """The meaning without its list of codes."""
    return CODE_LABEL.sub("", meaning).strip(" ，,；;、")


def explain_names(text: str, frame: pd.DataFrame, chinese: bool) -> str:
    """Put the meaning next to every unclear column name: 「金额（amt）」, or amt (amount)."""
    meanings = frame.attrs.get("meanings", {})
    for name in meanings:
        for code, label in code_labels(frame, name).items():
            if chinese:
                text = re.sub(rf"(?<=「{re.escape(name)}」是){code}(?![\d（])|(?<=「{re.escape(name)}={code})(?=」)", lambda match: f"{match[0]}（{label}）", text)
                text = text.replace(f"「{name}={code}（", f"「{plain_meaning(meaning_of(frame, name, True))}={code}（")
            else:
                text = re.sub(rf"\b{re.escape(name)}(?: is |=){code}(?!\d| \()", lambda match: f"{match[0]} ({label})", text)
    for name in sorted(meanings, key=len, reverse=True):
        meaning = plain_meaning(meaning_of(frame, name, chinese))
        if meaning in {"", name}:
            continue
        if chinese:
            repeated = sum(plain_meaning(meaning_of(frame, other, True)) == meaning for other in meanings) > 1 or meaning in frame
            text = text.replace(f"「{name}」", f"「{meaning}」" if len(name) > MAX_NAME_LENGTH and not repeated else f"「{meaning}（{name}）」")
        else:
            text = re.sub(rf"(?<![\w(]){re.escape(name)}(?!\w| \()", lambda match: f"{match[0]} ({meaning})", text)
    return text
