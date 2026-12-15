"""Pandas-based validation and cleaning for the supplied retail datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PRODUCT_COLUMNS = {"product_id", "category", "unit_cost", "unit_price"}
SALES_COLUMNS = {
    "transaction_id",
    "date",
    "store_id",
    "product_id",
    "quantity",
    "unit_price",
    "discount_pct",
    "sales_value",
}
SALES_NUMERIC_COLUMNS = ["quantity", "unit_price", "discount_pct", "sales_value"]
MONEY_TOLERANCE = 0.01


@dataclass(frozen=True)
class PreprocessingResult:
    products: pd.DataFrame
    sales: pd.DataFrame
    report: dict[str, dict[str, int]]


class RetailDataPreprocessor:
    """Cleans source CSV data in memory without modifying the input files."""

    def __init__(self, source_directory: str | Path) -> None:
        self.source_directory = Path(source_directory)

    def run(self) -> PreprocessingResult:
        products_source = pd.read_csv(
            self.source_directory / "products.csv",
            dtype={"product_id": "string"},
            encoding="utf-8-sig",
        )
        sales_source = pd.read_csv(
            self.source_directory / "retail_sales.csv",
            dtype={
                "transaction_id": "string",
                "store_id": "string",
                "product_id": "string",
            },
            encoding="utf-8-sig",
        )

        products, product_report = self.clean_products(products_source)
        sales, sales_report = self.clean_sales(sales_source, products["product_id"])

        report = {
            "products": product_report,
            "sales": sales_report,
        }
        return PreprocessingResult(products, sales, report)

    @staticmethod
    def _require_columns(
        dataframe: pd.DataFrame, required_columns: set[str], dataset_name: str
    ) -> None:
        missing_columns = required_columns.difference(dataframe.columns)
        if missing_columns:
            names = ", ".join(sorted(missing_columns))
            raise ValueError(f"{dataset_name} dataset is missing required columns: {names}.")

    @staticmethod
    def clean_products(source: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        RetailDataPreprocessor._require_columns(source, PRODUCT_COLUMNS, "Products")
        frame = source.copy()
        frame["product_id"] = frame["product_id"].astype("string").str.strip()
        frame["category"] = frame["category"].astype("string").str.strip()

        required_text_missing = (
            frame["product_id"].isna()
            | frame["product_id"].eq("")
            | frame["category"].isna()
            | frame["category"].eq("")
        )
        for column in ("unit_cost", "unit_price"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        numeric_missing = frame[["unit_cost", "unit_price"]].isna().any(axis=1)
        finite_values = pd.Series(
            np.isfinite(frame["unit_cost"]) & np.isfinite(frame["unit_price"]),
            index=frame.index,
        )
        invalid_prices = (frame["unit_cost"] < 0) | (frame["unit_price"] <= 0)
        invalid_rows = required_text_missing | numeric_missing | ~finite_values | invalid_prices
        valid = frame.loc[~invalid_rows].copy()

        duplicate_ids = valid["product_id"].duplicated(keep="first")
        duplicates_removed = int(duplicate_ids.sum())
        valid = valid.loc[~duplicate_ids].reset_index(drop=True)

        report = {
            "source_rows": int(len(source)),
            "clean_rows": int(len(valid)),
            "rejected_rows": int(invalid_rows.sum()) + duplicates_removed,
            "rows_with_missing_id_or_category": int(required_text_missing.sum()),
            "rows_with_invalid_cost_or_price": int(
                (numeric_missing | ~finite_values | invalid_prices).sum()
            ),
            "duplicate_product_ids_removed": duplicates_removed,
        }
        return valid, report

    @staticmethod
    def clean_sales(
        source: pd.DataFrame, valid_product_ids: pd.Series
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        RetailDataPreprocessor._require_columns(source, SALES_COLUMNS, "Sales")
        frame = source.copy()
        for column in ("transaction_id", "store_id", "product_id"):
            frame[column] = frame[column].astype("string").str.strip()

        required_text_missing = pd.Series(False, index=frame.index)
        for column in ("transaction_id", "store_id", "product_id"):
            required_text_missing |= frame[column].isna() | frame[column].eq("")

        parsed_dates = pd.to_datetime(frame["date"], errors="coerce")
        invalid_dates = parsed_dates.isna()
        frame["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

        for column in SALES_NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        numeric_frame = frame[SALES_NUMERIC_COLUMNS]
        invalid_numeric = numeric_frame.isna().any(axis=1) | ~np.isfinite(numeric_frame).all(axis=1)
        quantity = frame["quantity"]
        fractional_quantity = ~np.isclose(quantity.fillna(0) % 1, 0)
        invalid_quantity = quantity.isna() | (quantity <= 0) | fractional_quantity
        invalid_unit_price = frame["unit_price"].isna() | (frame["unit_price"] <= 0)
        invalid_discount = (
            frame["discount_pct"].isna()
            | (frame["discount_pct"] < 0)
            | (frame["discount_pct"] > 1)
        )
        invalid_sales_value = frame["sales_value"].isna() | (frame["sales_value"] < 0)
        unknown_products = ~frame["product_id"].isin(valid_product_ids)
        expected_sales_value = (
            frame["quantity"] * frame["unit_price"] * (1 - frame["discount_pct"])
        ).round(2)
        inconsistent_sales_value = (
            frame["sales_value"] - expected_sales_value
        ).abs() > MONEY_TOLERANCE

        invalid_rows = (
            required_text_missing
            | invalid_dates
            | invalid_numeric
            | invalid_quantity
            | invalid_unit_price
            | invalid_discount
            | invalid_sales_value
            | unknown_products
            | inconsistent_sales_value
        )
        valid = frame.loc[~invalid_rows].copy()
        duplicate_transactions = valid["transaction_id"].duplicated(keep="first")
        duplicate_count = int(duplicate_transactions.sum())
        valid = valid.loc[~duplicate_transactions].reset_index(drop=True)

        report = {
            "source_rows": int(len(source)),
            "clean_rows": int(len(valid)),
            "rejected_rows": int(invalid_rows.sum()) + duplicate_count,
            "rows_with_missing_identifiers": int(required_text_missing.sum()),
            "rows_with_invalid_dates": int(invalid_dates.sum()),
            "rows_with_invalid_numeric_values": int(invalid_numeric.sum()),
            "rows_with_invalid_quantities": int(invalid_quantity.sum()),
            "rows_with_invalid_unit_prices": int(invalid_unit_price.sum()),
            "rows_with_invalid_discounts": int(invalid_discount.sum()),
            "rows_with_invalid_sales_values": int(invalid_sales_value.sum()),
            "rows_with_unknown_products": int(unknown_products.sum()),
            "rows_with_inconsistent_sales_values": int(inconsistent_sales_value.sum()),
            "duplicate_transaction_ids_removed": duplicate_count,
        }
        return valid, report
