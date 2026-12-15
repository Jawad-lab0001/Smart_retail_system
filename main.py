"""Main Tkinter desktop entry point for the Smart Retail System."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import pandas as pd

from data_preprocessing import RetailDataPreprocessor
from retail_core import (
    CallbackStockObserver,
    CsvDataLoader,
    HistoricalDemandModel,
    InventoryService,
    ProductFactory,
    RetailError,
    SalesService,
    SqliteRetailRepository,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(r"C:\Users\admin.GM1-13-15\Downloads")


class RetailApplication:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Smart Retail System")
        self.root.geometry("1060x720")
        self.root.minsize(850, 580)

        self.preprocessing = RetailDataPreprocessor(DATA_DIR).run()
        self.loader = CsvDataLoader()
        self.repository = SqliteRetailRepository(ROOT / "retail.db")
        initial_products = self.loader.load_products_dataframe(
            self.preprocessing.products
        )
        if not initial_products:
            raise RuntimeError("No valid products remain after preprocessing.")
        self.repository.seed_products(initial_products)
        history = self.loader.load_sales_dataframe(
            self.preprocessing.sales,
            {product.product_id for product in initial_products},
        )
        self.inventory = InventoryService(self.repository)
        self.sales = SalesService(self.repository, self.inventory)
        self.predictor = HistoricalDemandModel(history)
        self.inventory.add_observer(
            CallbackStockObserver(self._show_low_stock_alert)
        )

        self._build_ui()
        self.refresh_products()
        self.refresh_reports()
        self.refresh_predictions()

    def _build_ui(self) -> None:
        header = ttk.Frame(self.root, padding=(12, 10))
        header.pack(fill="x")
        ttk.Label(header, text="Smart Retail System", font=("Segoe UI", 18, "bold")).pack(
            side="left"
        )
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.products_tab = ttk.Frame(self.tabs, padding=10)
        self.reports_tab = ttk.Frame(self.tabs, padding=10)
        self.predictions_tab = ttk.Frame(self.tabs, padding=10)
        self.data_tab = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(self.products_tab, text="Products & Inventory")
        self.tabs.add(self.reports_tab, text="Sales & Inventory Reports")
        self.tabs.add(self.predictions_tab, text="Demand Predictions")
        self.tabs.add(self.data_tab, text="CSV Data Preview")
        self._build_products_tab()
        self._build_reports_tab()
        self._build_predictions_tab()
        self._build_data_tab()

    def _build_products_tab(self) -> None:
        form = ttk.LabelFrame(self.products_tab, text="Product details", padding=8)
        form.pack(fill="x")
        self.product_fields: dict[str, tk.StringVar] = {}
        labels = [
            ("Product ID", "product_id"), ("Name", "name"), ("Category", "category"),
            ("Unit cost", "unit_cost"), ("Unit price", "unit_price"),
            ("In stock", "stock"), ("Reorder level", "reorder"),
        ]
        for index, (label, key) in enumerate(labels):
            row, column = divmod(index, 4)
            cell = ttk.Frame(form)
            cell.grid(row=row, column=column, sticky="ew", padx=4, pady=3)
            ttk.Label(cell, text=label).pack(anchor="w")
            value = tk.StringVar()
            self.product_fields[key] = value
            ttk.Entry(cell, textvariable=value, width=19).pack(fill="x")
            form.columnconfigure(column, weight=1)
        buttons = ttk.Frame(form)
        buttons.grid(row=2, column=0, columnspan=4, sticky="w", padx=4, pady=5)
        ttk.Button(buttons, text="Save product", command=self.save_product).pack(side="left")
        ttk.Button(buttons, text="Clear form", command=self.clear_product_form).pack(
            side="left", padx=6
        )
        ttk.Button(buttons, text="Remove selected", command=self.remove_product).pack(
            side="left"
        )

        filters = ttk.Frame(self.products_tab, padding=(0, 8))
        filters.pack(fill="x")
        ttk.Label(filters, text="Search").pack(side="left")
        self.search_var = tk.StringVar()
        search_entry = ttk.Entry(filters, textvariable=self.search_var, width=30)
        search_entry.pack(side="left", padx=(6, 14))
        self.search_var.trace_add("write", lambda *_: self.refresh_products())
        ttk.Label(filters, text="Category").pack(side="left")
        self.category_filter = tk.StringVar(value="All")
        self.category_combo = ttk.Combobox(
            filters, textvariable=self.category_filter, state="readonly", width=20
        )
        self.category_combo.pack(side="left", padx=6)
        self.category_combo.bind("<<ComboboxSelected>>", lambda _event: self.refresh_products())

        self.product_tree = self._tree(
            self.products_tab,
            ("product_id", "name", "category", "unit_cost", "unit_price", "stock", "reorder"),
            ("ID", "Name", "Category", "Cost", "Price", "In stock", "Reorder at"),
            height=12,
        )
        self.product_tree.bind("<<TreeviewSelect>>", self._select_product)

        stock_form = ttk.LabelFrame(self.products_tab, text="Inventory adjustment / sale", padding=8)
        stock_form.pack(fill="x", pady=(8, 0))
        ttk.Label(stock_form, text="Product ID").grid(row=0, column=0, sticky="w")
        self.action_product_id = tk.StringVar()
        ttk.Entry(stock_form, textvariable=self.action_product_id, width=16).grid(
            row=0, column=1, padx=5
        )
        ttk.Label(stock_form, text="Quantity").grid(row=0, column=2, sticky="w")
        self.action_quantity = tk.StringVar(value="1")
        ttk.Entry(stock_form, textvariable=self.action_quantity, width=10).grid(
            row=0, column=3, padx=5
        )
        ttk.Button(stock_form, text="Add stock", command=lambda: self.adjust_stock(1)).grid(
            row=0, column=4, padx=4
        )
        ttk.Button(
            stock_form, text="Record sale", command=self.record_sale
        ).grid(row=0, column=5, padx=4)
        ttk.Label(stock_form, text="Discount %").grid(row=0, column=6, sticky="w")
        self.discount_var = tk.StringVar(value="0")
        ttk.Entry(stock_form, textvariable=self.discount_var, width=8).grid(
            row=0, column=7, padx=5
        )
        ttk.Label(stock_form, text="Channel").grid(row=1, column=0, sticky="w")
        self.sale_channel = tk.StringVar(value="In-store")
        ttk.Combobox(
            stock_form,
            textvariable=self.sale_channel,
            values=("In-store", "Online"),
            state="readonly",
            width=12,
        ).grid(row=1, column=1, padx=5)
        ttk.Label(stock_form, text="Address").grid(row=1, column=2, sticky="w")
        self.delivery_address = tk.StringVar()
        ttk.Entry(stock_form, textvariable=self.delivery_address, width=24).grid(
            row=1, column=3, columnspan=3, padx=5, sticky="w"
        )

    def _build_reports_tab(self) -> None:
        self.report_summary = ttk.Label(self.reports_tab, font=("Segoe UI", 12, "bold"))
        self.report_summary.pack(anchor="w", pady=(0, 8))
        self.report_tree = self._tree(
            self.reports_tab,
            ("product_id", "name", "category", "stock", "reorder", "inventory_value", "status"),
            ("ID", "Name", "Category", "Stock", "Reorder at", "Stock value", "Status"),
            height=18,
        )
        ttk.Button(
            self.reports_tab, text="Refresh reports", command=self.refresh_reports
        ).pack(anchor="e", pady=8)

    def _build_predictions_tab(self) -> None:
        ttk.Label(
            self.predictions_tab,
            text=(
                "Random-forest predictions use monthly sales history. Demand classes are "
                "derived from historical monthly-quantity terciles. Confidence is tree "
                "agreement; the backtest below estimates accuracy on unseen months."
            ),
            wraplength=900,
        ).pack(anchor="w", pady=(0, 8))
        self.demand_metrics = ttk.Label(
            self.predictions_tab, text="", wraplength=900
        )
        self.demand_metrics.pack(anchor="w", pady=(0, 8))
        self.prediction_tree = self._tree(
            self.predictions_tab,
            ("product_id", "name", "demand", "confidence"),
            ("Product ID", "Product", "Predicted demand", "Confidence"),
            height=20,
        )
        ttk.Button(
            self.predictions_tab, text="Recalculate predictions",
            command=self.refresh_predictions,
        ).pack(anchor="e", pady=8)
        invalid_rows = (
            self.preprocessing.report["sales"]["rejected_rows"]
            + len(self.loader.sales_issues)
            + self.predictor.invalid_or_missing_rows
        )
        ttk.Label(
            self.predictions_tab,
            text=f"Source sales rows rejected during preprocessing: {invalid_rows}",
        ).pack(anchor="w")

    def _build_data_tab(self) -> None:
        product_report = self.preprocessing.report["products"]
        sales_report = self.preprocessing.report["sales"]
        ttk.Label(
            self.data_tab,
            text=(
                f"Cleaned source data loaded as pandas DataFrames. Showing the first five rows. "
                f"Products: {product_report['clean_rows']:,}/{product_report['source_rows']:,} "
                f"kept; sales: {sales_report['clean_rows']:,}/{sales_report['source_rows']:,} "
                f"kept ({sales_report['rejected_rows']:,} rejected)."
            ),
            wraplength=950,
        ).pack(anchor="w", pady=(0, 8))
        checks = (
            ("missing identifiers", "rows_with_missing_identifiers"),
            ("invalid dates", "rows_with_invalid_dates"),
            ("invalid numeric values", "rows_with_invalid_numeric_values"),
            ("invalid quantities", "rows_with_invalid_quantities"),
            ("unknown products", "rows_with_unknown_products"),
            ("inconsistent totals", "rows_with_inconsistent_sales_values"),
            ("duplicate transactions", "duplicate_transaction_ids_removed"),
        )
        rejection_details = ", ".join(
            f"{label}: {sales_report[key]}" for label, key in checks
        )
        ttk.Label(
            self.data_tab,
            text=f"Sales validation counts (checks may overlap): {rejection_details}",
            wraplength=950,
        ).pack(anchor="w", pady=(0, 8))
        preview_tabs = ttk.Notebook(self.data_tab)
        preview_tabs.pack(fill="both", expand=True)
        self._add_dataframe_preview(
            preview_tabs, "Retail sales", self.loader.sales_df
        )
        self._add_dataframe_preview(
            preview_tabs, "Products", self.loader.products_df
        )
        demand_columns = [
            "product_id", "target_month", "target_quantity", "demand"
        ]
        self._add_dataframe_preview(
            preview_tabs,
            "Monthly demand labels",
            self.predictor.training_data.loc[:, demand_columns],
        )

    @staticmethod
    def _add_dataframe_preview(
        notebook: ttk.Notebook, title: str, dataframe: pd.DataFrame
    ) -> None:
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text=f"{title} ({len(dataframe):,} rows)")
        tree_frame = ttk.Frame(frame)
        tree_frame.pack(fill="both", expand=True)
        columns = tuple(str(column) for column in dataframe.columns)
        tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=8)
        for column in columns:
            tree.heading(column, text=column.replace("_", " ").title())
            tree.column(column, width=125, minwidth=90, stretch=True)
        vertical_scrollbar = ttk.Scrollbar(
            tree_frame, orient="vertical", command=tree.yview
        )
        horizontal_scrollbar = ttk.Scrollbar(
            frame, orient="horizontal", command=tree.xview
        )
        tree.configure(
            yscrollcommand=vertical_scrollbar.set,
            xscrollcommand=horizontal_scrollbar.set,
        )
        tree.pack(side="left", fill="both", expand=True)
        vertical_scrollbar.pack(side="right", fill="y")
        horizontal_scrollbar.pack(fill="x")
        for _, row in dataframe.head(5).astype("string").fillna("").iterrows():
            tree.insert("", "end", values=tuple(str(value) for value in row.tolist()))

    @staticmethod
    def _tree(
        parent: ttk.Frame,
        columns: tuple[str, ...],
        headings: tuple[str, ...],
        height: int,
    ) -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        for column, heading in zip(columns, headings):
            tree.heading(column, text=heading)
            tree.column(column, width=115, anchor="w")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return tree

    def _show_error(self, error: Exception) -> None:
        messagebox.showerror("Unable to complete action", str(error), parent=self.root)

    def _show_low_stock_alert(self, product) -> None:
        messagebox.showwarning(
            "Low stock alert",
            f"{product.name} (ID {product.product_id}) has {product.stock_quantity} "
            f"unit(s) remaining.",
            parent=self.root,
        )

    def _product_from_form(self):
        fields = self.product_fields
        return ProductFactory.create(
            fields["product_id"].get(),
            fields["name"].get(),
            fields["category"].get(),
            fields["unit_cost"].get(),
            fields["unit_price"].get(),
            fields["stock"].get(),
            fields["reorder"].get(),
        )

    def save_product(self) -> None:
        try:
            product = self._product_from_form()
            exists = any(
                item.product_id == product.product_id
                for item in self.repository.list_products()
            )
            if exists:
                self.inventory.update_product(product)
            else:
                self.inventory.add_product(product)
            self.clear_product_form()
            self.refresh_products()
            self.refresh_reports()
        except (RetailError, ValueError) as error:
            self._show_error(error)

    def remove_product(self) -> None:
        selected = self.product_tree.selection()
        if not selected:
            self._show_error(ValueError("Select a product to remove."))
            return
        product_id = self.product_tree.item(selected[0], "values")[0]
        if not messagebox.askyesno(
            "Remove product", f"Remove product {product_id}?", parent=self.root
        ):
            return
        try:
            self.inventory.remove_product(product_id)
            self.clear_product_form()
            self.refresh_products()
            self.refresh_reports()
        except RetailError as error:
            self._show_error(error)

    def clear_product_form(self) -> None:
        for value in self.product_fields.values():
            value.set("")

    def _select_product(self, _event=None) -> None:
        selected = self.product_tree.selection()
        if not selected:
            return
        values = self.product_tree.item(selected[0], "values")
        for key, value in zip(
            ("product_id", "name", "category", "unit_cost", "unit_price", "stock", "reorder"),
            values,
        ):
            self.product_fields[key].set(value)
        self.action_product_id.set(values[0])

    def refresh_products(self) -> None:
        if not hasattr(self, "product_tree"):
            return
        categories = self.inventory.categories()
        self.category_combo["values"] = ["All", *categories]
        if self.category_filter.get() not in self.category_combo["values"]:
            self.category_filter.set("All")
        category = "" if self.category_filter.get() == "All" else self.category_filter.get()
        products = self.inventory.search_products(self.search_var.get(), category)
        self._replace_rows(
            self.product_tree,
            [
                (
                    item.product_id, item.name, item.category, f"{item.unit_cost:.2f}",
                    f"{item.unit_price:.2f}", item.stock_quantity, item.reorder_level,
                )
                for item in products
            ],
        )

    def adjust_stock(self, direction: int) -> None:
        try:
            quantity = int(self.action_quantity.get())
            if quantity <= 0:
                raise ValueError("Quantity must be a positive whole number.")
            self.inventory.change_stock(
                self.action_product_id.get(), direction * quantity
            )
            self.refresh_products()
            self.refresh_reports()
        except (RetailError, ValueError) as error:
            self._show_error(error)

    def record_sale(self) -> None:
        try:
            quantity = int(self.action_quantity.get())
            sale = self.sales.record_sale(
                self.action_product_id.get(),
                quantity,
                self.discount_var.get(),
                channel=self.sale_channel.get(),
                delivery_address=self.delivery_address.get(),
            )
            messagebox.showinfo(
                "Sale recorded", f"Sale total: ${sale.total:.2f}", parent=self.root
            )
            self.refresh_products()
            self.refresh_reports()
        except (RetailError, ValueError) as error:
            self._show_error(error)

    def refresh_reports(self) -> None:
        if not hasattr(self, "report_tree"):
            return
        count, revenue = self.repository.sales_totals()
        products = self.repository.list_products()
        low_count = sum(item.stock_quantity <= item.reorder_level for item in products)
        self.report_summary.config(
            text=f"Recorded transactions: {count}    Revenue: ${revenue:,.2f}    "
            f"Low-stock products: {low_count}"
        )
        self._replace_rows(
            self.report_tree,
            [
                (
                    item.product_id, item.name, item.category, item.stock_quantity,
                    item.reorder_level, f"${item.stock_quantity * item.unit_cost:,.2f}",
                    "LOW" if item.stock_quantity <= item.reorder_level else "OK",
                )
                for item in products
            ],
        )

    def refresh_predictions(self) -> None:
        try:
            predictions = self.predictor.predict(self.repository.list_products())
            evaluation = self.predictor.evaluate()
            accuracy = evaluation["accuracy"]
            if accuracy is None:
                self.demand_metrics.config(
                    text="Backtest unavailable: there is not enough historical data."
                )
            else:
                months = ", ".join(evaluation["months"])
                self.demand_metrics.config(
                    text=(
                        f"Walk-forward backtest ({months}; "
                        f"{evaluation['sample_count']} product-months): "
                        f"accuracy {float(accuracy):.1%}, "
                        f"macro F1 {float(evaluation['macro_f1']):.1%}, "
                        f"baselines: majority "
                        f"{float(evaluation['baseline_accuracy']):.1%}, "
                        f"previous month "
                        f"{float(evaluation['previous_month_baseline_accuracy']):.1%}, "
                        f"same month last year "
                        f"{float(evaluation['seasonal_baseline_accuracy']):.1%}. "
                        "These scores measure the derived historical labels, "
                        "not independently supplied demand truth."
                    )
                )
            self._replace_rows(
                self.prediction_tree,
                [
                    (
                        item["product_id"], item["name"], item["demand"],
                        "—" if item["confidence"] is None
                        else f'{float(item["confidence"]):.1%}',
                    )
                    for item in predictions
                ],
            )
        except (RuntimeError, ValueError) as error:
            self._show_error(error)

    @staticmethod
    def _replace_rows(tree: ttk.Treeview, rows: list[tuple]) -> None:
        tree.delete(*tree.get_children())
        for row in rows:
            tree.insert("", "end", values=row)


def main() -> None:
    root = tk.Tk()
    try:
        RetailApplication(root)
    except (OSError, RuntimeError, ValueError) as error:
        messagebox.showerror("Startup error", str(error), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
