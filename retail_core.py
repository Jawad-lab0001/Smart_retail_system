"""Domain models and services for the Smart Retail System."""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Protocol
from uuid import uuid4

import numpy as np
import pandas as pd


class RetailError(Exception):
    """Base class for expected retail application errors."""


class ValidationError(RetailError):
    """Raised when supplied data is not valid for an operation."""


class NotFoundError(RetailError):
    """Raised when a requested product does not exist."""


@dataclass(frozen=True)
class User(ABC):
    """Base abstraction for people authorised to use the retail system."""

    username: str

    @property
    @abstractmethod
    def role_name(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Cashier(User):
    @property
    def role_name(self) -> str:
        return "Cashier"


@dataclass(frozen=True)
class Manager(User):
    @property
    def role_name(self) -> str:
        return "Manager"


@dataclass
class Product(ABC):
    product_id: str
    name: str
    category: str
    unit_cost: float
    unit_price: float

    @property
    @abstractmethod
    def stock_quantity(self) -> int:
        """Return the quantity currently in stock."""


@dataclass
class InventoryProduct(Product):
    stock_quantity: int = 50
    reorder_level: int = 5

    def __post_init__(self) -> None:
        self.product_id = str(self.product_id).strip()
        self.name = self.name.strip()
        self.category = self.category.strip()
        if not self.product_id or not self.name or not self.category:
            raise ValidationError("Product ID, name and category are required.")
        if self.unit_cost < 0 or self.unit_price <= 0:
            raise ValidationError("Cost cannot be negative and price must be positive.")
        if self.stock_quantity < 0 or self.reorder_level < 0:
            raise ValidationError("Stock and reorder level cannot be negative.")
        if int(self.stock_quantity) != self.stock_quantity:
            raise ValidationError("Stock quantity must be a whole number.")
        if int(self.reorder_level) != self.reorder_level:
            raise ValidationError("Reorder level must be a whole number.")
        self.stock_quantity = int(self.stock_quantity)
        self.reorder_level = int(self.reorder_level)


class ProductFactory:
    """Centralises validated creation of inventory-managed products."""

    @staticmethod
    def create(
        product_id: str,
        name: str,
        category: str,
        unit_cost: float,
        unit_price: float,
        stock_quantity: int = 50,
        reorder_level: int = 5,
    ) -> InventoryProduct:
        try:
            cost, price = float(unit_cost), float(unit_price)
            stock, reorder = int(stock_quantity), int(reorder_level)
        except (TypeError, ValueError) as exc:
            raise ValidationError("Cost, price and inventory values must be numeric.") from exc
        if not all(map(lambda value: value == value and abs(value) != float("inf"), (cost, price))):
            raise ValidationError("Cost and price must be finite numbers.")
        if stock != float(stock_quantity) or reorder != float(reorder_level):
            raise ValidationError("Stock and reorder level must be whole numbers.")
        return InventoryProduct(
            str(product_id), str(name), str(category), cost, price, stock, reorder
        )


@dataclass(frozen=True)
class SaleLine:
    """A product and quantity owned by a sales transaction."""

    product_id: str
    quantity: int
    unit_price: float
    discount_pct: float
    total: float


@dataclass(frozen=True)
class SalesTransaction(ABC):
    """Common abstraction for sales made through every channel."""

    transaction_id: str
    product_id: str
    sold_at: str
    quantity: int
    unit_price: float
    discount_pct: float
    total: float
    lines: tuple[SaleLine, ...] = field(init=False)

    @property
    @abstractmethod
    def channel(self) -> str:
        raise NotImplementedError

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "lines",
            (SaleLine(
                self.product_id,
                self.quantity,
                self.unit_price,
                self.discount_pct,
                self.total,
            ),),
        )


@dataclass(frozen=True)
class InStoreSale(SalesTransaction):
    register_id: str = "counter-1"

    @property
    def channel(self) -> str:
        return "In-store"


@dataclass(frozen=True)
class OnlineSale(SalesTransaction):
    delivery_address: str = ""

    @property
    def channel(self) -> str:
        return "Online"


# Backward-compatible name for existing callers and tests.
Sale = InStoreSale


class StockObserver(Protocol):
    def on_low_stock(self, product: InventoryProduct) -> None: ...


class CallbackStockObserver:
    def __init__(self, callback: Callable[[InventoryProduct], None]) -> None:
        self.callback = callback

    def on_low_stock(self, product: InventoryProduct) -> None:
        self.callback(product)


class SqliteRetailRepository:
    """Persists the editable catalogue, stock levels and recorded transactions."""

    def __init__(self, database_path: str | Path) -> None:
        self.connection = sqlite3.connect(str(database_path))
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_cost REAL NOT NULL,
                unit_price REAL NOT NULL,
                stock_quantity INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sales (
                transaction_id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                sold_at TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                discount_pct REAL NOT NULL,
                total REAL NOT NULL,
                channel TEXT NOT NULL DEFAULT 'In-store',
                register_id TEXT NOT NULL DEFAULT 'counter-1',
                delivery_address TEXT NOT NULL DEFAULT '',
                FOREIGN KEY(product_id) REFERENCES products(product_id)
            );
            """
        )
        sale_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(sales)")
        }
        if "channel" not in sale_columns:
            self.connection.execute(
                "ALTER TABLE sales ADD COLUMN channel TEXT NOT NULL DEFAULT 'In-store'"
            )
        if "register_id" not in sale_columns:
            self.connection.execute(
                "ALTER TABLE sales ADD COLUMN register_id TEXT NOT NULL DEFAULT 'counter-1'"
            )
        if "delivery_address" not in sale_columns:
            self.connection.execute(
                "ALTER TABLE sales ADD COLUMN delivery_address TEXT NOT NULL DEFAULT ''"
            )
        self.connection.commit()

    def seed_products(self, products: Iterable[InventoryProduct]) -> None:
        if self.connection.execute("SELECT COUNT(*) FROM products").fetchone()[0]:
            return
        with self.connection:
            self.connection.executemany(
                """INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [self._product_values(product) for product in products],
            )

    @staticmethod
    def _product_values(product: InventoryProduct) -> tuple:
        return (
            product.product_id,
            product.name,
            product.category,
            product.unit_cost,
            product.unit_price,
            product.stock_quantity,
            product.reorder_level,
        )

    @staticmethod
    def _row_product(row: sqlite3.Row) -> InventoryProduct:
        return ProductFactory.create(
            row["product_id"], row["name"], row["category"],
            row["unit_cost"], row["unit_price"],
            row["stock_quantity"], row["reorder_level"],
        )

    def list_products(self) -> list[InventoryProduct]:
        rows = self.connection.execute(
            "SELECT * FROM products ORDER BY product_id"
        ).fetchall()
        return [self._row_product(row) for row in rows]

    def get_product(self, product_id: str) -> InventoryProduct:
        row = self.connection.execute(
            "SELECT * FROM products WHERE product_id = ?", (str(product_id),)
        ).fetchone()
        if row is None:
            raise NotFoundError("Product was not found.")
        return self._row_product(row)

    def save_product(self, product: InventoryProduct) -> None:
        with self.connection:
            self.connection.execute(
                """INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(product_id) DO UPDATE SET
                   name=excluded.name, category=excluded.category,
                   unit_cost=excluded.unit_cost, unit_price=excluded.unit_price,
                   stock_quantity=excluded.stock_quantity,
                   reorder_level=excluded.reorder_level""",
                self._product_values(product),
            )

    def delete_product(self, product_id: str) -> None:
        try:
            with self.connection:
                cursor = self.connection.execute(
                    "DELETE FROM products WHERE product_id = ?", (str(product_id),)
                )
                if cursor.rowcount == 0:
                    raise NotFoundError("Product was not found.")
        except sqlite3.IntegrityError as exc:
            raise ValidationError("A product with recorded sales cannot be removed.") from exc

    def set_stock(self, product_id: str, stock_quantity: int) -> InventoryProduct:
        product = self.get_product(product_id)
        updated = ProductFactory.create(
            product.product_id, product.name, product.category,
            product.unit_cost, product.unit_price, stock_quantity, product.reorder_level,
        )
        self.save_product(updated)
        return updated

    def record_sale(self, sale: SalesTransaction) -> None:
        with self.connection:
            row = self.connection.execute(
                "SELECT stock_quantity FROM products WHERE product_id = ?",
                (sale.product_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Product was not found.")
            if row["stock_quantity"] < sale.quantity:
                raise ValidationError("Sale quantity exceeds available stock.")
            self.connection.execute(
                "UPDATE products SET stock_quantity = stock_quantity - ? WHERE product_id = ?",
                (sale.quantity, sale.product_id),
            )
            register_id = getattr(sale, "register_id", "counter-1")
            delivery_address = getattr(sale, "delivery_address", "")
            self.connection.execute(
                """INSERT INTO sales
                   (transaction_id, product_id, sold_at, quantity, unit_price,
                    discount_pct, total, channel, register_id, delivery_address)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    sale.transaction_id, sale.product_id, sale.sold_at, sale.quantity,
                    sale.unit_price, sale.discount_pct, sale.total, sale.channel,
                    register_id, delivery_address,
                ),
            )

    def list_sales(self) -> list[SalesTransaction]:
        rows = self.connection.execute(
            "SELECT * FROM sales ORDER BY sold_at DESC"
        ).fetchall()
        transactions: list[SalesTransaction] = []
        for row in rows:
            values = dict(row)
            common = {
                "transaction_id": values["transaction_id"],
                "product_id": values["product_id"],
                "sold_at": values["sold_at"],
                "quantity": values["quantity"],
                "unit_price": values["unit_price"],
                "discount_pct": values["discount_pct"],
                "total": values["total"],
            }
            if values["channel"] == "Online":
                transactions.append(OnlineSale(
                    **common,
                    delivery_address=values["delivery_address"],
                ))
            else:
                transactions.append(InStoreSale(
                    **common,
                    register_id=values["register_id"],
                ))
        return transactions

    def sales_totals(self) -> tuple[int, float]:
        row = self.connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(total), 0) FROM sales"
        ).fetchone()
        return int(row[0]), float(row[1])

    def close(self) -> None:
        self.connection.close()


class CsvDataLoader:
    """Loads source CSVs as pandas DataFrames and records malformed rows."""

    def __init__(self) -> None:
        self.product_issues: list[str] = []
        self.sales_issues: list[str] = []
        self.products_df = pd.DataFrame()
        self.sales_df = pd.DataFrame()

    def load_products(self, path: str | Path) -> list[InventoryProduct]:
        dataframe = pd.read_csv(
            Path(path), dtype={"product_id": "string"}, encoding="utf-8-sig"
        )
        return self.load_products_dataframe(dataframe)

    def load_products_dataframe(
        self, dataframe: pd.DataFrame
    ) -> list[InventoryProduct]:
        products: list[InventoryProduct] = []
        self.products_df = dataframe.copy()
        for index, row in self.products_df.iterrows():
            line = index + 2
            try:
                product_id = row.get("product_id")
                category = row.get("category")
                unit_cost = row.get("unit_cost")
                unit_price = row.get("unit_price")
                if any(
                    self._is_missing(value)
                    for value in (product_id, category, unit_cost, unit_price)
                ):
                    raise ValidationError(
                        "Product ID, category, unit cost and unit price are required."
                    )
                name = row.get("name")
                if self._is_missing(name) or not str(name).strip():
                    name = f"Product {product_id}"
                products.append(
                    ProductFactory.create(
                        product_id, name, category, unit_cost, unit_price
                    )
                )
            except (TypeError, ValueError, ValidationError) as exc:
                self.product_issues.append(f"Line {line}: {exc}")
        return products

    def load_sales_history(
        self,
        path: str | Path,
        valid_product_ids: set[str] | None = None,
    ) -> list[dict[str, str | float]]:
        dataframe = pd.read_csv(
            Path(path), dtype={"product_id": "string"}, encoding="utf-8-sig"
        )
        return self.load_sales_dataframe(dataframe, valid_product_ids)

    def load_sales_dataframe(
        self,
        dataframe: pd.DataFrame,
        valid_product_ids: set[str] | None = None,
    ) -> list[dict[str, str | float]]:
        records: list[dict[str, str | float]] = []
        self.sales_df = dataframe.copy()
        for index, row in self.sales_df.iterrows():
            line = index + 2
            try:
                raw_product_id = row.get("product_id")
                raw_quantity = row.get("quantity")
                raw_date = row.get("date")
                if any(
                    self._is_missing(value)
                    for value in (raw_product_id, raw_quantity, raw_date)
                ):
                    raise ValueError("product ID, date and quantity are required")
                product_id = str(raw_product_id).strip()
                quantity = float(raw_quantity)
                parsed_date = date.fromisoformat(str(raw_date))
                if not product_id or quantity <= 0 or not self._finite(quantity):
                    raise ValueError("product ID and positive finite quantity are required")
                if valid_product_ids is not None and product_id not in valid_product_ids:
                    raise ValueError(f"unknown product ID {product_id}")
                records.append({
                    "product_id": product_id,
                    "date": parsed_date.isoformat(),
                    "quantity": quantity,
                })
            except (TypeError, ValueError) as exc:
                self.sales_issues.append(f"Line {line}: {exc}")
        return records

    @staticmethod
    def _is_missing(value: object) -> bool:
        return bool(pd.isna(value))

    @staticmethod
    def _finite(value: float) -> bool:
        return value == value and abs(value) != float("inf")


class InventoryService:
    def __init__(
        self,
        repository: SqliteRetailRepository,
        observers: Iterable[StockObserver] = (),
    ) -> None:
        self.repository = repository
        self.observers = list(observers)

    def add_observer(self, observer: StockObserver) -> None:
        self.observers.append(observer)

    def add_product(self, product: InventoryProduct) -> None:
        if any(item.product_id == product.product_id for item in self.repository.list_products()):
            raise ValidationError("A product with this ID already exists.")
        self.repository.save_product(product)

    def update_product(self, product: InventoryProduct) -> None:
        previous = self.repository.get_product(product.product_id)
        self.repository.save_product(product)
        self.notify_if_low_stock(previous, product)

    def remove_product(self, product_id: str) -> None:
        self.repository.delete_product(product_id)

    def search_products(self, query: str = "", category: str = "") -> list[InventoryProduct]:
        query, category = query.casefold().strip(), category.casefold().strip()
        return [
            product for product in self.repository.list_products()
            if (not query or query in product.product_id.casefold()
                or query in product.name.casefold()
                or query in product.category.casefold())
            and (not category or product.category.casefold() == category)
        ]

    def categories(self) -> list[str]:
        return sorted({product.category for product in self.repository.list_products()})

    def low_stock_products(self) -> list[InventoryProduct]:
        return [
            product for product in self.repository.list_products()
            if product.stock_quantity <= product.reorder_level
        ]

    def notify_if_low_stock(
        self, previous: InventoryProduct, updated: InventoryProduct
    ) -> None:
        was_low = previous.stock_quantity <= previous.reorder_level
        is_low = updated.stock_quantity <= updated.reorder_level
        if is_low and not was_low:
            for observer in self.observers:
                observer.on_low_stock(updated)

    def change_stock(self, product_id: str, adjustment: int) -> InventoryProduct:
        if isinstance(adjustment, bool) or not isinstance(adjustment, int) or adjustment == 0:
            raise ValidationError("Stock adjustment must be a non-zero whole number.")
        current = self.repository.get_product(product_id)
        new_stock = current.stock_quantity + adjustment
        if new_stock < 0:
            raise ValidationError("Stock cannot become negative.")
        updated = self.repository.set_stock(product_id, new_stock)
        self.notify_if_low_stock(current, updated)
        return updated


class SalesService:
    def __init__(
        self,
        repository: SqliteRetailRepository,
        inventory: InventoryService | None = None,
    ) -> None:
        self.repository = repository
        self.inventory = inventory

    def record_sale(
        self,
        product_id: str,
        quantity: int,
        discount_pct: float = 0,
        channel: str = "in_store",
        delivery_address: str = "",
        register_id: str = "counter-1",
    ) -> SalesTransaction:
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
            raise ValidationError("Sale quantity must be a positive whole number.")
        try:
            discount = float(discount_pct)
        except (TypeError, ValueError) as exc:
            raise ValidationError("Discount must be a number from 0 to 100.") from exc
        if not CsvDataLoader._finite(discount) or not 0 <= discount <= 100:
            raise ValidationError("Discount must be a number from 0 to 100.")
        product = self.repository.get_product(product_id)
        if quantity > product.stock_quantity:
            raise ValidationError("Sale quantity exceeds available stock.")
        total = round(quantity * product.unit_price * (1 - discount / 100), 2)
        common = (
            uuid4().hex,
            product.product_id,
            datetime.now().isoformat(timespec="seconds"),
            quantity,
            product.unit_price,
            discount,
            total,
        )
        normalized_channel = channel.strip().casefold()
        if normalized_channel in {"online", "web", "delivery"}:
            sale: SalesTransaction = OnlineSale(
                *common,
                delivery_address=delivery_address.strip(),
            )
        else:
            sale = InStoreSale(*common, register_id=register_id.strip())
        self.repository.record_sale(sale)
        if self.inventory is not None:
            updated = self.repository.get_product(product.product_id)
            self.inventory.notify_if_low_stock(product, updated)
        return sale


class DemandPredictionProvider(ABC):
    """Replaceable boundary for demand prediction implementations."""

    @abstractmethod
    def predict(self, products: Iterable[InventoryProduct]) -> list[dict[str, object]]:
        raise NotImplementedError


class HistoricalDemandModel(DemandPredictionProvider):
    """Random-forest classifier trained on product-level monthly sales history."""

    FEATURE_COLUMNS = (
        "product_index",
        "month_number",
        "previous_month_quantity",
        "previous_year_same_month_quantity",
        "average_3_month_quantity",
        "average_6_month_quantity",
        "average_12_month_quantity",
    )
    DATASET_COLUMNS = (
        "product_id",
        "target_month",
        *FEATURE_COLUMNS,
        "target_quantity",
        "demand",
    )

    def __init__(self, history: Iterable[dict[str, str | float]]) -> None:
        self.history = list(history)
        self.invalid_or_missing_rows = 0
        self._quantities: dict[str, dict[str, float]] = {}
        self._prepare_history()
        self._product_ids = sorted(self._quantities)
        self._product_indexes = {
            product_id: index for index, product_id in enumerate(self._product_ids)
        }
        self._months: list[str] = []
        self.training_data = self._build_training_data()

    def _prepare_history(self) -> None:
        for row in self.history:
            try:
                product_id = str(row["product_id"]).strip()
                quantity = float(row["quantity"])
                month = str(row["date"])[:7]
                datetime.strptime(month, "%Y-%m")
                if not product_id or quantity <= 0 or not CsvDataLoader._finite(quantity):
                    raise ValueError
                by_month = self._quantities.setdefault(product_id, {})
                by_month[month] = by_month.get(month, 0.0) + quantity
            except (KeyError, TypeError, ValueError):
                self.invalid_or_missing_rows += 1

    @staticmethod
    def _month_range(start: str, end: str) -> list[str]:
        start_year, start_month = map(int, start.split("-"))
        end_year, end_month = map(int, end.split("-"))
        result: list[str] = []
        year, month = start_year, start_month
        while (year, month) <= (end_year, end_month):
            result.append(f"{year:04d}-{month:02d}")
            month += 1
            if month == 13:
                year, month = year + 1, 1
        return result

    @staticmethod
    def _features(product_number: int, month_number: int, values: list[float]) -> list[float]:
        return [
            product_number,
            month_number,
            values[-1],
            values[-12],
            sum(values[-3:]) / 3,
            sum(values[-6:]) / 6,
            sum(values[-12:]) / 12,
        ]

    @staticmethod
    def _demand_labels(
        quantities: np.ndarray, low_cut: float, high_cut: float
    ) -> list[str]:
        return np.select(
            [quantities <= low_cut, quantities <= high_cut],
            ["Low", "Medium"],
            default="High",
        ).tolist()

    @staticmethod
    def _new_classifier():
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise RuntimeError(
                "Demand prediction requires the packages in requirements.txt."
            ) from exc
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=42,
        )

    def _build_training_data(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        if not self._product_ids:
            return pd.DataFrame(columns=self.DATASET_COLUMNS)
        all_months = sorted(month for monthly in self._quantities.values() for month in monthly)
        self._months = self._month_range(all_months[0], all_months[-1])

        for product_id in self._product_ids:
            monthly = self._quantities[product_id]
            values = [monthly.get(month, 0.0) for month in self._months]
            for target_index in range(12, len(values)):
                feature_values = self._features(
                    self._product_indexes[product_id],
                    target_index % 12 + 1,
                    values[target_index - 12:target_index],
                )
                rows.append({
                    "product_id": product_id,
                    "target_month": self._months[target_index],
                    **dict(zip(self.FEATURE_COLUMNS, feature_values)),
                    "target_quantity": values[target_index],
                })

        dataset = pd.DataFrame.from_records(rows)
        if dataset.empty:
            return pd.DataFrame(columns=self.DATASET_COLUMNS)

        low_cut, high_cut = np.quantile(
            dataset["target_quantity"].to_numpy(dtype=float), [1 / 3, 2 / 3]
        )
        dataset["demand"] = self._demand_labels(
            dataset["target_quantity"].to_numpy(dtype=float),
            float(low_cut),
            float(high_cut),
        )
        return dataset.loc[:, self.DATASET_COLUMNS]

    def evaluate(self, holdout_months: int = 6) -> dict[str, object]:
        """Walk forward through recent months without training on future targets."""
        try:
            from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        except ImportError as exc:
            raise RuntimeError(
                "Demand evaluation requires the packages in requirements.txt."
            ) from exc

        if holdout_months <= 0:
            raise ValueError("The number of holdout months must be positive.")
        months = sorted(self.training_data["target_month"].unique())
        if len(months) < 2:
            return {
                "accuracy": None,
                "macro_f1": None,
                "balanced_accuracy": None,
                "baseline_accuracy": None,
                "previous_month_baseline_accuracy": None,
                "seasonal_baseline_accuracy": None,
                "sample_count": 0,
                "months": [],
            }

        test_months = months[-holdout_months:]
        actual_labels: list[str] = []
        predicted_labels: list[str] = []
        baseline_labels: list[str] = []
        previous_month_labels: list[str] = []
        seasonal_labels: list[str] = []

        for test_month in test_months:
            train_rows = self.training_data.loc[
                self.training_data["target_month"] < test_month
            ]
            test_rows = self.training_data.loc[
                self.training_data["target_month"] == test_month
            ]
            if len(train_rows) < 12 or test_rows.empty:
                continue

            train_quantities = train_rows["target_quantity"].to_numpy(dtype=float)
            low_cut, high_cut = np.quantile(train_quantities, [1 / 3, 2 / 3])
            train_labels = self._demand_labels(
                train_quantities, float(low_cut), float(high_cut)
            )
            test_labels = self._demand_labels(
                test_rows["target_quantity"].to_numpy(dtype=float),
                float(low_cut),
                float(high_cut),
            )
            classifier = self._new_classifier()
            classifier.fit(
                train_rows.loc[:, self.FEATURE_COLUMNS].to_numpy(dtype=float),
                train_labels,
            )
            test_features = test_rows.loc[:, self.FEATURE_COLUMNS].to_numpy(dtype=float)
            predictions = classifier.predict(test_features).tolist()
            baseline_label = pd.Series(train_labels).value_counts().idxmax()
            previous_month = self._demand_labels(
                test_rows["previous_month_quantity"].to_numpy(dtype=float),
                float(low_cut),
                float(high_cut),
            )
            previous_year = self._demand_labels(
                test_rows["previous_year_same_month_quantity"].to_numpy(dtype=float),
                float(low_cut),
                float(high_cut),
            )

            actual_labels.extend(test_labels)
            predicted_labels.extend(predictions)
            baseline_labels.extend([baseline_label] * len(test_labels))
            previous_month_labels.extend(previous_month)
            seasonal_labels.extend(previous_year)

        if not actual_labels:
            return {
                "accuracy": None,
                "macro_f1": None,
                "balanced_accuracy": None,
                "baseline_accuracy": None,
                "previous_month_baseline_accuracy": None,
                "seasonal_baseline_accuracy": None,
                "sample_count": 0,
                "months": [],
            }

        return {
            "accuracy": float(accuracy_score(actual_labels, predicted_labels)),
            "macro_f1": float(f1_score(
                actual_labels,
                predicted_labels,
                labels=["Low", "Medium", "High"],
                average="macro",
                zero_division=0,
            )),
            "balanced_accuracy": float(
                balanced_accuracy_score(actual_labels, predicted_labels)
            ),
            "baseline_accuracy": float(
                accuracy_score(actual_labels, baseline_labels)
            ),
            "previous_month_baseline_accuracy": float(
                accuracy_score(actual_labels, previous_month_labels)
            ),
            "seasonal_baseline_accuracy": float(
                accuracy_score(actual_labels, seasonal_labels)
            ),
            "sample_count": len(actual_labels),
            "months": test_months,
        }

    def predict(self, products: Iterable[InventoryProduct]) -> list[dict[str, object]]:
        product_list = list(products)
        unavailable = [
            {"product_id": product.product_id, "name": product.name,
             "demand": "Unavailable", "confidence": None}
            for product in product_list
        ]
        if len(self.training_data) < 12:
            return unavailable

        classifier = self._new_classifier()
        classifier.fit(
            self.training_data.loc[:, self.FEATURE_COLUMNS].to_numpy(dtype=float),
            self.training_data["demand"].tolist(),
        )

        predictions: list[dict[str, object]] = []
        for product in product_list:
            product_id = product.product_id
            monthly = self._quantities.get(product_id)
            if not monthly or product_id not in self._product_indexes:
                predictions.append({
                    "product_id": product_id, "name": product.name,
                    "demand": "Unavailable", "confidence": None,
                })
                continue
            values = [monthly.get(month, 0.0) for month in self._months]
            if len(values) < 12:
                predictions.append({
                    "product_id": product_id, "name": product.name,
                    "demand": "Unavailable", "confidence": None,
                })
                continue
            last_month = datetime.strptime(self._months[-1], "%Y-%m")
            next_month_number = last_month.month % 12 + 1
            item_features = self._features(
                self._product_indexes[product_id], next_month_number, values[-12:]
            )
            probabilities = classifier.predict_proba([item_features])[0]
            class_index = int(np.argmax(probabilities))
            predictions.append({
                "product_id": product_id,
                "name": product.name,
                "demand": str(classifier.classes_[class_index]),
                "confidence": round(float(probabilities[class_index]), 3),
            })
        return predictions
