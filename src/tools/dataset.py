"""Shared dataset loading, types and column helpers."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from src.csv_reader import read_csv_export

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "hdb_resale.csv"
PERIOD = re.compile(r"\d{4}(?:-(?:Q[1-4]|H[12]|\d{2}(?:-\d{2})?))?")
GROUPED_NUMBER = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


class AnalysisError(ValueError):
    """The table cannot give this result."""


@dataclass(frozen=True)
class AnalysisContext:
    dataset: pd.DataFrame
    source: str
    output_dir: Path


@dataclass(frozen=True)
class PreparedDataset:
    frame: pd.DataFrame
    steps: tuple[dict, ...]


def load_dataset(path: Path | BinaryIO = DATA_PATH) -> pd.DataFrame:
    """Load a CSV, defaulting to the repository's demonstration dataset. The notes on how it was read are in attrs."""
    frame, notes = read_csv_export(path)
    frame.attrs.update(notes=notes, repeated=int(frame.duplicated().sum()))
    return frame


def column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        raise AnalysisError(f"Invalid columns. Available columns: {', '.join(df.columns)}")
    return df[name]


def finite_numbers(values: pd.Series) -> pd.Series:
    original = values
    values = pd.to_numeric(original, errors="coerce")
    if not (is_numeric_dtype(original) or is_datetime64_any_dtype(original)) and values.isna().any():
        text = original.astype("string").str.strip()
        grouped = text.str.fullmatch(GROUPED_NUMBER).fillna(False).astype(bool)
        if grouped.any():
            values = pd.to_numeric(text.mask(grouped, text.str.replace(",", "", regex=False)), errors="coerce")
            values = values.astype("int64" if values.notna().all() and values.mod(1).eq(0).all() else "float64")
    return values.replace([float("inf"), -float("inf")], float("nan"))


def numeric_column(df: pd.DataFrame, name: str) -> pd.Series:
    values = finite_numbers(column(df, name))
    if not values.notna().any():
        raise AnalysisError(f"Column {name!r} contains no valid numeric values.")
    return values


def date_values(values: pd.Series) -> pd.Series | None:
    """Read a column as dates when nearly all of its values are dates."""
    if is_datetime64_any_dtype(values):
        return pd.to_datetime(values, utc=True).dt.tz_localize(None)
    if is_numeric_dtype(values) or is_bool_dtype(values):
        return None
    present = values.dropna()
    if present.empty or not present.astype("string").str.match(r"\s*\d{4}[-/]\d{1,2}").mean() >= 0.9:
        return None
    dates = pd.to_datetime(values.astype("string"), format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
    return dates if dates.notna().sum() >= 0.9 * len(present) else None


def period_bounds(value: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the first and last moment of 2024, 2024-H1, 2024-Q1, 2024-03 or 2024-03-15."""
    year, _, half = value.partition("-H")
    if half:
        return pd.Period(f"{year}Q{2 * int(half) - 1}").start_time, pd.Period(f"{year}Q{2 * int(half)}").end_time
    period = pd.Period(value.replace("-Q", "Q"))
    return period.start_time, period.end_time
