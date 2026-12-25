"""Filter and clean a working table. A saved version replays these functions on the original table."""

from operator import ge, gt, le, lt
from typing import Literal

import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from .dataset import AnalysisError, PreparedDataset, column, date_values, finite_numbers, period_bounds
from .formulas import formula_values

Scalar = str | int | float | bool
FilterOperator = Literal["equals", "not_equals", "in", "contains", "greater_than", "at_least", "less_than", "at_most",
                         "not_in", "in_period", "is_empty", "not_empty"]
LIST_OPERATORS = {"in", "not_in", "in_period"}
ORDER_OPERATORS = {"greater_than": gt, "at_least": ge, "less_than": lt, "at_most": le}


def missing_mask(values: pd.Series) -> pd.Series:
    missing = values.isna()
    if not (is_numeric_dtype(values) or is_datetime64_any_dtype(values)):
        missing |= values.astype("string").str.strip().eq("").fillna(False)
    return missing


def selected_columns(frame: pd.DataFrame, columns: list[str] | None) -> list[str]:
    names = list(frame.columns if columns is None else dict.fromkeys(columns))
    if not names:
        raise AnalysisError("Choose at least one column.")
    for name in names:
        column(frame, name)
    return names


def filter_frame(frame: pd.DataFrame, column_name: str, operator: FilterOperator,
                 value: Scalar | list[Scalar] | None = None) -> pd.DataFrame:
    values = column(frame, column_name)
    if operator in {"is_empty", "not_empty"}:
        missing = missing_mask(values)
        return frame.loc[missing if operator == "is_empty" else ~missing].copy()
    if operator in LIST_OPERATORS and (not isinstance(value, list) or not value):
        raise AnalysisError(f"The {operator} operator needs a nonempty list of values.")
    if operator not in LIST_OPERATORS and isinstance(value, list):
        raise AnalysisError("Use a single value with this operator, or use in for a list.")
    requested = value if isinstance(value, list) else [value]
    valid = ~missing_mask(values)
    if operator != "contains" and (dates := date_values(values)) is not None:
        values = dates
    if operator == "in_period":
        if not is_datetime64_any_dtype(values):
            raise AnalysisError("A period needs a date column.")
        matched = pd.Series(False, index=frame.index)
        for first, last in map(period_bounds, map(str, value)):
            matched |= values.between(first, last)
    elif operator == "contains":
        if not isinstance(value, str) or not value.strip():
            raise AnalysisError("The contains operator needs nonempty text.")
        matched = values.astype("string").str.casefold().str.contains(value.strip().casefold(), regex=False, na=False)
    else:
        if is_datetime64_any_dtype(values):
            operands = pd.to_datetime(pd.Series(requested, dtype="string"), format="ISO8601", utc=True, errors="coerce")
            values = pd.to_datetime(values, utc=True)
        elif operator in ORDER_OPERATORS or (is_numeric_dtype(values) and not is_bool_dtype(values)):
            operands = finite_numbers(pd.Series(requested))
            values = finite_numbers(values)
            if valid.any() and not values.notna().any():
                raise AnalysisError("This column has no comparable numbers. Convert a date column before an ordered date filter.")
        else:
            operands = pd.Series(requested, dtype="string").str.strip().str.casefold()
            values = values.astype("string").str.strip().str.casefold()
        if operands.isna().any():
            raise AnalysisError("The requested value is incompatible with the filter column type.")
        valid &= values.notna()
        if operator in ORDER_OPERATORS:
            matched = ORDER_OPERATORS[operator](values, operands.iloc[0])
        else:
            matched = values.isin(operands)
            if operator in {"not_equals", "not_in"}:
                matched = ~matched
    return frame.loc[(valid & matched).fillna(False)].copy()


def drop_missing_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    usable = pd.Series(True, index=frame.index)
    for name in selected_columns(frame, columns):
        usable &= ~missing_mask(frame[name])
    return frame.loc[usable].copy()


def drop_duplicate_frame(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    fields = None if columns is None else selected_columns(frame, columns)
    return frame.drop_duplicates(subset=fields)


def convert_frame_column(frame: pd.DataFrame, column_name: str, data_type: Literal["number", "date", "text"],
                         date_format: str | None = None) -> pd.DataFrame:
    original = column(frame, column_name)
    missing = missing_mask(original)
    if data_type == "number":
        converted = finite_numbers(original)
    elif data_type == "date":
        converted = pd.to_datetime(original.astype("string"), format=date_format or "ISO8601", errors="coerce", utc=True)
    else:
        converted = original.astype("string").str.strip()
    converted = converted.mask(missing)
    if data_type != "text" and (~missing).any() and not converted.notna().any():
        raise AnalysisError("No values could be converted. Check the requested type or date format.")
    return frame.assign(**{column_name: converted})


def add_frame_column(frame: pd.DataFrame, column_name: str, expression: str) -> pd.DataFrame:
    return frame.assign(**{column_name: formula_values(frame, expression)})


def apply_step(prepared: PreparedDataset | None, frame: pd.DataFrame, tool: str, parameters: dict) -> PreparedDataset:
    """Run one step on the prepared table, or on the frame when nothing was prepared yet, and record it."""
    before = frame if prepared is None else prepared.frame
    after = PREPARATION_FUNCTIONS[tool](before, **parameters)
    after.attrs.update(before.attrs)
    if tool == "drop_duplicates":
        after.attrs["repeated"] = int(after.duplicated().sum())
    step = {"tool": tool, "parameters": parameters, "rows_before": len(before), "rows_after": len(after),
            "detail": f"{tool}: {len(before):,} → {len(after):,} rows."}
    return PreparedDataset(after, (*(prepared.steps if prepared else ()), step))


PREPARATION_FUNCTIONS = {
    "filter_rows": filter_frame,
    "drop_missing": drop_missing_frame,
    "drop_duplicates": drop_duplicate_frame,
    "convert_column": convert_frame_column,
    "add_column": add_frame_column,
}
