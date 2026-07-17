import pandas as pd
import pytest

from real_estate_ml.data import remove_outliers_iqr, validate_required_columns


def test_validate_required_columns_accepts_complete_schema() -> None:
    dataframe = pd.DataFrame(
        columns=[
            "Governorate",
            "Delegation",
            "Locality",
            "Nature",
            "Type of Real Estate",
            "Surface",
            "Price",
        ]
    )

    validate_required_columns(dataframe)


def test_validate_required_columns_reports_missing_columns() -> None:
    dataframe = pd.DataFrame({"Price": [100_000]})

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_required_columns(dataframe)


def test_remove_outliers_iqr_removes_extreme_value() -> None:
    dataframe = pd.DataFrame({"Price": [90, 100, 105, 110, 10_000]})

    cleaned = remove_outliers_iqr(dataframe, "Price")

    assert cleaned["Price"].max() == 110
    assert len(cleaned) == 4
