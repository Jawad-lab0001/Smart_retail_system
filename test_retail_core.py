import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from data_preprocessing import RetailDataPreprocessor
from retail_core import (
    CallbackStockObserver,
    CsvDataLoader,
    HistoricalDemandModel,
    InventoryService,
    Cashier,
    InStoreSale,
    Manager,
    OnlineSale,
    SaleLine,
    ProductFactory,
    SalesService,
    SqliteRetailRepository,
    ValidationError,
)


class RetailCoreTests(unittest.TestCase):
    def setUp(self):
        self.repository = SqliteRetailRepository(":memory:")
        self.product = ProductFactory.create("P1", "Tea", "Grocery", 2, 5, 8, 5)
        self.second_product = ProductFactory.create("P2", "Lamp", "Home", 10, 20, 12, 3)
        self.repository.seed_products([self.product, self.second_product])
        self.alerts = []
        self.inventory = InventoryService(
            self.repository,
            [CallbackStockObserver(self.alerts.append)],
        )
        self.sales = SalesService(self.repository, self.inventory)

    def tearDown(self):
        self.repository.close()

    def test_user_roles_and_sales_channel_hierarchy(self):
        cashier = Cashier("cashier1")
        manager = Manager("manager1")
        self.assertEqual("Cashier", cashier.role_name)
        self.assertEqual("Manager", manager.role_name)

        in_store = InStoreSale(
            "T1", "P1", "2026-01-01", 2, 5.0, 0.0, 10.0, register_id="R2"
        )
        online = OnlineSale(
            "T2", "P1", "2026-01-02", 1, 5.0, 10.0, 4.5,
            delivery_address="1 Main Street",
        )
        self.assertEqual("In-store", in_store.channel)
        self.assertEqual("Online", online.channel)
        self.assertEqual("P1", in_store.lines[0].product_id)
        self.assertIsInstance(in_store.lines[0], SaleLine)

    def test_product_creation_search_and_invalid_data(self):
        created = ProductFactory.create("P3", "Coffee", "Grocery", "1.5", "4", 7, 2)
        self.inventory.add_product(created)
        self.assertEqual(["P1", "P3"], [
            product.product_id for product in self.inventory.search_products(category="Grocery")
        ])
        self.assertEqual(["P2"], [
            product.product_id for product in self.inventory.search_products("lamp")
        ])
        with self.assertRaises(ValidationError):
            ProductFactory.create("P4", "", "Grocery", 1, 2)
        with self.assertRaises(ValidationError):
            self.inventory.add_product(created)

    def test_pandas_csv_loader_builds_dataframes_and_skips_missing_sales(self):
        with TemporaryDirectory() as temporary_directory:
            products_path = Path(temporary_directory) / "products.csv"
            sales_path = Path(temporary_directory) / "sales.csv"
            products_path.write_text(
                "product_id,category,unit_cost,unit_price\n"
                "1,Grocery,2.50,5.00\n",
                encoding="utf-8",
            )
            sales_path.write_text(
                "transaction_id,date,product_id,quantity\n"
                "T1,2024-01-01,1,2\n"
                "T2,2024-01-02,1,\n",
                encoding="utf-8",
            )
            loader = CsvDataLoader()

            products = loader.load_products(products_path)
            history = loader.load_sales_history(sales_path, {"1"})

        self.assertIsInstance(loader.products_df, pd.DataFrame)
        self.assertIsInstance(loader.sales_df, pd.DataFrame)
        self.assertEqual(1, len(products))
        self.assertEqual("Product 1", products[0].name)
        self.assertEqual(1, len(history))
        self.assertEqual(1, len(loader.sales_issues))

    def test_preprocessing_cleans_in_memory_and_reports_rejected_rows(self):
        with TemporaryDirectory() as temporary_directory:
            source_directory = Path(temporary_directory)
            (source_directory / "products.csv").write_text(
                "product_id,category,unit_cost,unit_price\n"
                "P1, Grocery ,1,3\n"
                "P2,Home,5,8\n"
                "P2,Duplicate,7,9\n"
                "P3,Invalid,-1,4\n",
                encoding="utf-8",
            )
            (source_directory / "retail_sales.csv").write_text(
                "transaction_id,date,store_id,product_id,quantity,unit_price,"
                "discount_pct,sales_value\n"
                "T1,2024-01-01,S1,P1,2,3,0,6\n"
                "T2,2024-01-02,S1,P1,,3,0,6\n"
                "T3,2024-01-03,S1,UNKNOWN,1,3,0,3\n"
                "T1,2024-01-01,S1,P1,2,3,0,6\n",
                encoding="utf-8",
            )

            products_source = (source_directory / "products.csv").read_text(
                encoding="utf-8"
            )
            sales_source = (source_directory / "retail_sales.csv").read_text(
                encoding="utf-8"
            )
            result = RetailDataPreprocessor(source_directory).run()

            self.assertEqual(2, len(result.products))
            self.assertEqual("Grocery", result.products.loc[0, "category"])
            self.assertEqual(1, len(result.sales))
            self.assertEqual(2, result.report["products"]["rejected_rows"])
            self.assertEqual(3, result.report["sales"]["rejected_rows"])
            self.assertEqual(
                products_source,
                (source_directory / "products.csv").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                sales_source,
                (source_directory / "retail_sales.csv").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                {"products.csv", "retail_sales.csv"},
                {path.name for path in source_directory.iterdir()},
            )

    def test_inventory_update_low_stock_and_invalid_adjustment(self):
        updated = self.inventory.change_stock("P1", -3)
        self.assertEqual(5, updated.stock_quantity)
        self.assertEqual(1, len(self.alerts))
        self.assertEqual(["P1"], [
            product.product_id for product in self.inventory.low_stock_products()
        ])
        with self.assertRaises(ValidationError):
            self.inventory.change_stock("P1", -6)
        with self.assertRaises(ValidationError):
            self.inventory.change_stock("P1", 0)

    def test_sale_total_stock_update_and_validation(self):
        sale = self.sales.record_sale("P1", 2, 10)
        self.assertEqual(9.0, sale.total)
        self.assertEqual(6, self.repository.get_product("P1").stock_quantity)
        self.assertEqual(1, self.repository.sales_totals()[0])
        online_sale = self.sales.record_sale(
            "P1", 1, 0, channel="Online", delivery_address="1 Main Street"
        )
        self.assertEqual("Online", online_sale.channel)
        self.assertEqual("1 Main Street", online_sale.delivery_address)
        self.assertEqual("P1", online_sale.lines[0].product_id)
        with self.assertRaises(ValidationError):
            self.sales.record_sale("P1", 0)
        with self.assertRaises(ValidationError):
            self.sales.record_sale("P1", 99)
        with self.assertRaises(ValidationError):
            self.sales.record_sale("P1", 1, 101)

    def test_sale_notifies_observer_when_reorder_level_is_crossed(self):
        self.sales.record_sale("P1", 3)
        self.assertEqual(1, len(self.alerts))
        self.assertEqual(5, self.alerts[0].stock_quantity)

    def test_reorder_level_update_notifies_when_stock_becomes_low(self):
        updated = ProductFactory.create("P2", "Lamp", "Home", 10, 20, 12, 12)
        self.inventory.update_product(updated)
        self.assertEqual(1, len(self.alerts))
        self.assertEqual("P2", self.alerts[0].product_id)

    def test_demand_model_labels_correct_products_and_handles_missing_data(self):
        history = []
        for product_id in ("P1", "P2"):
            for month_index in range(24):
                year = 2023 + month_index // 12
                month = month_index % 12 + 1
                quantity = (
                    2 + month_index % 3
                    if product_id == "P1"
                    else 15 + month_index * 2
                )
                history.append({
                    "product_id": product_id,
                    "date": date(year, month, 1).isoformat(),
                    "quantity": quantity,
                })
        history.append({"product_id": "P1", "date": "invalid", "quantity": None})
        model = HistoricalDemandModel(history)
        self.assertIn("demand", model.training_data.columns)
        self.assertEqual(
            {"Low", "Medium", "High"},
            set(model.training_data["demand"].unique()),
        )
        products = [
            self.product,
            self.second_product,
            ProductFactory.create("P3", "No history", "Other", 1, 2),
        ]
        predictions = model.predict(products)
        by_id = {result["product_id"]: result for result in predictions}
        self.assertEqual({"P1", "P2", "P3"}, set(by_id))
        self.assertIn(by_id["P1"]["demand"], {"Low", "Medium", "High"})
        self.assertIn(by_id["P2"]["demand"], {"Low", "Medium", "High"})
        self.assertEqual("Unavailable", by_id["P3"]["demand"])
        self.assertEqual(1, model.invalid_or_missing_rows)
        self.assertIsNotNone(by_id["P1"]["confidence"])
        evaluation = model.evaluate(holdout_months=3)
        self.assertEqual(6, evaluation["sample_count"])
        self.assertGreaterEqual(float(evaluation["accuracy"]), 0)
        self.assertLessEqual(float(evaluation["accuracy"]), 1)
        self.assertIn("seasonal_baseline_accuracy", evaluation)
        with self.assertRaises(ValueError):
            model.evaluate(holdout_months=0)


if __name__ == "__main__":
    unittest.main()
