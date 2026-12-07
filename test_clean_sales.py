import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd

from clean_sales import clean_sales


class TestCleanSales(unittest.TestCase):
    def test_clean_outputs_constraints_on_corrupted_dataset(self):
        clean_df = pd.read_csv("data/clean/sales.csv")
        dup_df = pd.read_csv("data/clean/duplicates.csv")
        quar_df = pd.read_csv("data/clean/quarantine.csv")

        with open("data/clean/cleaning_report.json", "r", encoding="utf-8") as f:
            report = json.load(f)

        # Уникальность sale_id, неотрицательная цена и положительное количество
        self.assertTrue(clean_df["sale_id"].is_unique)
        self.assertTrue(clean_df["sale_id"].notna().all())
        self.assertTrue((clean_df["price"] >= 0).all())
        self.assertTrue((clean_df["quantity"] > 0).all())

        # Разделение исходов и равенство input = clean + duplicates + quarantine
        self.assertTrue(report["balance_check"])
        self.assertEqual(
            report["input_rows"],
            len(clean_df) + len(dup_df) + len(quar_df),
        )
        self.assertNotIn("duplicate_sale_id", set(quar_df["reject_reason"]))

    def test_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1 = clean_sales(Path("data/sales_corrupted.csv"), Path(tmp1))
            r2 = clean_sales(Path("data/sales_corrupted.csv"), Path(tmp2))

            self.assertEqual(r1, r2)
            self.assertEqual(
                Path(tmp1, "sales.csv").read_bytes(),
                Path(tmp2, "sales.csv").read_bytes(),
            )
            self.assertEqual(
                Path(tmp1, "quarantine.csv").read_bytes(),
                Path(tmp2, "quarantine.csv").read_bytes(),
            )
            self.assertEqual(
                Path(tmp1, "duplicates.csv").read_bytes(),
                Path(tmp2, "duplicates.csv").read_bytes(),
            )

    def test_normalization_comma_decimal_and_atomic_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "mini.csv"
            out_dir = tmp_path / "out"

            src.write_text(
                " sale_id , order_id , customer_id , product_id , date , category , quantity , price , status \n"
                '1,10,100,5,2025-05-10,"  электроника ",2,"1500,50","  PAID "\n'
                "1,10,100,5,2025-05-10,Электроника,2,1500.50,paid\n"
                "2,11,101,6,2025-05-11,Книги,1,abc,paid\n"
                "3,12,102,7,2099-01-01,Дом,1,500,paid\n"
                "4,13,103,8,2025-05-12,Спорт,0,500,paid\n",
                encoding="utf-8",
            )

            report = clean_sales(src, out_dir)
            clean_df = pd.read_csv(out_dir / "sales.csv")
            quar_df = pd.read_csv(out_dir / "quarantine.csv")
            dup_df = pd.read_csv(out_dir / "duplicates.csv")

            self.assertEqual(report["input_rows"], 5)
            self.assertEqual(report["clean_rows"], 1)
            self.assertEqual(report["duplicate_rows"], 1)
            self.assertEqual(report["quarantine_rows"], 3)
            self.assertTrue(report["balance_check"])

            # Проверка нормализации пробелов, регистра и цены с запятой
            self.assertEqual(float(clean_df.loc[0, "price"]), 1500.50)
            self.assertEqual(clean_df.loc[0, "category"], "Электроника")
            self.assertEqual(clean_df.loc[0, "status"], "paid")

            # Неверное число не превращено в 0 и разделено по причинам
            self.assertEqual(
                set(quar_df["reject_reason"]),
                {"invalid_price", "out_of_range_date", "non_positive_quantity"},
            )
            self.assertEqual(list(dup_df["reject_reason"]), ["duplicate_sale_id"])


if __name__ == "__main__":
    unittest.main()
