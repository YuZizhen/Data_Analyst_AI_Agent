"""Shared dataset loading, types and column helpers."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from langchain_core.tools import ToolException
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "hdb_resale.csv"
CHART_COLOR = "#147d83"
DEFAULT_PREVIEW_ROWS = 10
GROUPED_NUMBER = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


@dataclass(frozen=True)
class AnalysisContext:
    dataset: pd.DataFrame
    source: str
    output_dir: Path


@dataclass(frozen=True)
class PreparedDataset:
    frame: pd.DataFrame
    steps: tuple[dict, ...]


def working_frame(context: AnalysisContext, state: dict) -> pd.DataFrame:
    prepared = state.get("prepared")
    return context.dataset if prepared is None else prepared.frame


def working_source(context: AnalysisContext, state: dict) -> str:
    prepared = state.get("prepared")
    if prepared is None:
        return context.source
    return f"{context.source} | Prepared data: {len(prepared.frame):,} of {len(context.dataset):,} original rows"


def load_dataset(path: Path | BinaryIO = DATA_PATH) -> pd.DataFrame:
    """Load a CSV, defaulting to the repository's demonstration dataset."""
    frame = pd.read_csv(path, low_memory=False)
    for name, values in frame.items():
        if is_numeric_dtype(values) or is_bool_dtype(values):
            continue
        text = values.dropna().astype("string").str.strip()
        text = text[text.ne("")]
        # Convert only when every value is a number and some use thousands separators.
        if text.str.fullmatch(GROUPED_NUMBER).any() and finite_numbers(text).notna().all():
            frame[name] = finite_numbers(values)
    return frame


def describe_dataset(df: pd.DataFrame) -> str:
    columns = ", ".join(f"{column} ({dtype})" for column, dtype in df.dtypes.items())
    return f"Rows: {len(df)}. Columns: {columns}"


def column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        raise ToolException(f"Invalid columns. Available columns: {', '.join(df.columns)}")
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
        raise ToolException(f"Column {name!r} contains no valid numeric values.")
    return values
