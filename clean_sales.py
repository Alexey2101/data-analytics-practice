import json
from pathlib import Path
import pandas as pd

ALLOWED_STATUSES = {"paid", "returned", "cancelled"}
CANONICAL_CATEGORIES = {
    "электроника": "Электроника",
    "книги": "Книги",
    "дом": "Дом",
    "спорт": "Спорт",
}
DATE_MIN = pd.Timestamp("2025-01-01")
DATE_MAX = pd.Timestamp("2025-12-31")


def clean_sales(
    src_path: Path = Path("data/sales_corrupted.csv"),
    out_dir: Path = Path("data/clean"),
) -> dict:
    """Очищает выгрузку продаж, разделяя строки на clean, duplicates и quarantine."""
    raw = pd.read_csv(src_path, dtype="string", keep_default_na=False)
    raw.columns = raw.columns.str.strip().str.lower()

    # Нормализация строковых полей: удаление пробелов и пустых строк -> <NA>
    work = raw.copy()
    for col in work.columns:
        work[col] = work[col].str.strip()
        work[col] = work[col].mask(work[col] == "", pd.NA)

    # Нормализация регистра для статуса и категории
    status_norm = work["status"].str.lower()
    category_norm = work["category"].str.lower().map(CANONICAL_CATEGORIES)

    # Явное преобразование чисел и дат (ошибочные числа -> NaN, без подмены на 0)
    sale_id_num = pd.to_numeric(work["sale_id"], errors="coerce")
    quantity_num = pd.to_numeric(work["quantity"], errors="coerce")
    price_str = work["price"].str.replace(",", ".", regex=False)
    price_num = pd.to_numeric(price_str, errors="coerce")
    date_parsed = pd.to_datetime(work["date"], errors="coerce", format="mixed")

    has_order_id = "order_id" in work.columns
    has_customer_id = "customer_id" in work.columns
    has_product_id = "product_id" in work.columns
    order_id_num = pd.to_numeric(work["order_id"], errors="coerce") if has_order_id else None
    customer_id_num = pd.to_numeric(work["customer_id"], errors="coerce") if has_customer_id else None
    product_id_num = pd.to_numeric(work["product_id"], errors="coerce") if has_product_id else None

    # Атомарная причина отклонения для каждой строки карантина (одна строка — одна чёткая причина)
    reason = pd.Series(pd.NA, index=work.index, dtype="string")

    def assign_reason(mask: pd.Series, label: str) -> None:
        nonlocal reason
        target = reason.isna() & mask.fillna(False)
        reason = reason.mask(target, label)

    # 1. Идентификатор продажи
    assign_reason(work["sale_id"].isna(), "missing_sale_id")
    assign_reason(sale_id_num.isna() | (sale_id_num <= 0) | (sale_id_num % 1 != 0), "invalid_sale_id")

    # 2. Дата и правило допустимого периода (собственный тип повреждения: out_of_range_date)
    assign_reason(work["date"].isna(), "missing_date")
    assign_reason(date_parsed.isna(), "invalid_date")
    assign_reason((date_parsed < DATE_MIN) | (date_parsed > DATE_MAX), "out_of_range_date")

    # 3. Количество
    assign_reason(work["quantity"].isna(), "missing_quantity")
    assign_reason(quantity_num.isna() | (quantity_num % 1 != 0), "invalid_quantity")
    assign_reason(quantity_num <= 0, "non_positive_quantity")

    # 4. Цена
    assign_reason(work["price"].isna(), "missing_price")
    assign_reason(price_num.isna(), "invalid_price")
    assign_reason(price_num < 0, "negative_price")

    # 5. Статус
    assign_reason(work["status"].isna(), "missing_status")
    assign_reason(~status_norm.isin(ALLOWED_STATUSES), "unknown_status")

    # 6. Категория
    assign_reason(work["category"].isna(), "missing_category")
    assign_reason(category_norm.isna(), "unknown_category")

    # 7. Связанные идентификаторы (если присутствуют)
    if has_order_id:
        assign_reason(work["order_id"].isna(), "missing_order_id")
        assign_reason(order_id_num.isna() | (order_id_num <= 0), "invalid_order_id")
    if has_customer_id:
        assign_reason(work["customer_id"].isna(), "missing_customer_id")
        assign_reason(customer_id_num.isna() | (customer_id_num <= 0), "invalid_customer_id")
    if has_product_id:
        assign_reason(work["product_id"].isna(), "missing_product_id")
        assign_reason(product_id_num.isna() | (product_id_num <= 0), "invalid_product_id")

    # Разделение на карантин и прошедшие формальную проверку
    quarantine_mask = reason.notna()
    quarantine = raw.loc[quarantine_mask].copy()
    quarantine["reject_reason"] = reason.loc[quarantine_mask]

    valid_df = work.loc[~quarantine_mask].copy()
    valid_df["sale_id"] = sale_id_num.loc[~quarantine_mask].astype("int64")
    valid_df["quantity"] = quantity_num.loc[~quarantine_mask].astype("int64")
    valid_df["price"] = price_num.loc[~quarantine_mask].astype("float64")
    valid_df["date"] = date_parsed.loc[~quarantine_mask].dt.strftime("%Y-%m-%d")
    valid_df["status"] = status_norm.loc[~quarantine_mask]
    valid_df["category"] = category_norm.loc[~quarantine_mask]
    if has_order_id:
        valid_df["order_id"] = order_id_num.loc[~quarantine_mask].astype("int64")
    if has_customer_id:
        valid_df["customer_id"] = customer_id_num.loc[~quarantine_mask].astype("int64")
    if has_product_id:
        valid_df["product_id"] = product_id_num.loc[~quarantine_mask].astype("int64")

    # Дубликаты по sale_id отделяются от карантина и от чистых строк
    dup_mask = valid_df.duplicated(subset=["sale_id"], keep="first")
    duplicates = valid_df.loc[dup_mask].copy()
    duplicates["reject_reason"] = "duplicate_sale_id"
    clean = valid_df.loc[~dup_mask].copy()

    # Сохранение результатов
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_dir / "sales.csv", index=False)
    duplicates.to_csv(out_dir / "duplicates.csv", index=False)
    quarantine.to_csv(out_dir / "quarantine.csv", index=False)

    quarantine_counts = {
        str(k): int(v)
        for k, v in quarantine["reject_reason"].value_counts().sort_index().items()
    }
    duplicate_counts = {"duplicate_sale_id": int(len(duplicates))} if len(duplicates) > 0 else {}

    input_count = int(len(raw))
    clean_count = int(len(clean))
    dup_count = int(len(duplicates))
    quarantine_count = int(len(quarantine))
    rejected_count = dup_count + quarantine_count

    assert input_count == clean_count + dup_count + quarantine_count

    report = {
        "input_rows": input_count,
        "clean_rows": clean_count,
        "duplicate_rows": dup_count,
        "quarantine_rows": quarantine_count,
        "rejected_rows": rejected_count,
        "rejected_share": round(rejected_count / input_count, 6) if input_count else 0.0,
        "balance_check": input_count == clean_count + dup_count + quarantine_count,
        "quarantine_reasons": quarantine_counts,
        "duplicate_reasons": duplicate_counts,
        "custom_rule": {
            "reason": "out_of_range_date",
            "description": "Отклонение дат за пределами отчётного периода 2025-01-01 — 2025-12-31",
        },
    }

    with open(out_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


if __name__ == "__main__":
    summary = clean_sales()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
