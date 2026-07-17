from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/tunisia-real-estate.csv")
REQUIRED_COLUMNS = {"Nature", "Price", "Surface", "Type of Real Estate"}


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Place the CSV inside data/raw/."
        )

    dataframe = pd.read_csv(path)

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    return dataframe


def summarize_nature(dataframe: pd.DataFrame) -> pd.DataFrame:
    summary = (
        dataframe.groupby("Nature", dropna=False)
        .agg(
            listings=("Price", "size"),
            missing_prices=("Price", lambda values: values.isna().sum()),
            median_price=("Price", "median"),
            mean_price=("Price", "mean"),
            minimum_price=("Price", "min"),
            maximum_price=("Price", "max"),
            median_surface=("Surface", "median"),
        )
        .sort_values("listings", ascending=False)
    )

    summary["percentage"] = (
        summary["listings"] / len(dataframe) * 100
    ).round(2)

    return summary


def main() -> None:
    dataframe = load_dataset(DATA_PATH)
    summary = summarize_nature(dataframe)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)

    print(f"\nDataset shape: {dataframe.shape}")
    print("\nNature categories:")
    print(summary.to_string())

    print("\nProperty types per Nature category:")
    cross_table = pd.crosstab(
        dataframe["Nature"],
        dataframe["Type of Real Estate"],
    )
    print(cross_table.to_string())

    output_path = Path("docs/nature_segment_summary.csv")
    summary.to_csv(output_path)
    print(f"\nSummary written to: {output_path}")


if __name__ == "__main__":
    main()