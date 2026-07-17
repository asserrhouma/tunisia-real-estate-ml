"""Data validation and cleaning helpers."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


REQUIRED_COLUMNS = {
    "Governorate",
    "Delegation",
    "Locality",
    "Nature",
    "Type of Real Estate",
    "Surface",
    "Price",
}


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> None:
    """Raise a clear error when required dataset columns are missing."""
    missing = set(required_columns) - set(dataframe.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns: {missing_list}")


def remove_outliers_iqr(
    dataframe: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """Return rows inside the IQR bounds for a numerical column."""
    if multiplier <= 0:
        raise ValueError("multiplier must be greater than zero")
    if column not in dataframe.columns:
        raise KeyError(f"Column not found: {column}")

    series = dataframe[column].dropna()
    if series.empty:
        return dataframe.iloc[0:0].copy()

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    return dataframe[
        dataframe[column].between(lower_bound, upper_bound, inclusive="both")
    ].copy()
