from pathlib import Path
import numpy as np
import pandas as pd

# Seed дня 6 (совпадает с generate_sales.py)
SEED = 42

src = Path("data/sales_100k.csv")
dst = Path("data/sales_corrupted.csv")

df = pd.read_csv(src, dtype=str)
rng = np.random.default_rng(SEED)

n = len(df)
perm = rng.permutation(n)

# Разделяем непересекающиеся группы строк для каждого типа повреждения (> 2% от 100 000)
cursor = 0


def take(count: int) -> np.ndarray:
    global cursor
    idx = perm[cursor : cursor + count]
    cursor += count
    return idx


idx_missing_sale_id = take(300)
idx_missing_date = take(300)
idx_invalid_date = take(300)
idx_out_of_range_date = take(350)  # Собственный тип повреждения: дата вне отчётного периода (2025)
idx_bad_qty = take(300)
idx_neg_price = take(350)
idx_bad_price = take(250)
idx_bad_status = take(350)
idx_missing_cat = take(150)

# Группа для дубликатов (возьмём из неповреждённых строк)
idx_dup_source = take(400)

# Группа валидных строк со «сложным» форматированием (пробелы, регистр, запятая в цене)
idx_noisy_format = take(500)

# 1. Пустые поля
df.loc[idx_missing_sale_id, "sale_id"] = ""
df.loc[idx_missing_date, "date"] = ""
df.loc[idx_missing_cat, "category"] = ""

# 2. Некорректные даты (ошибки формата)
bad_dates = np.array(["2025-13-45", "not_a_date", "32/01/2025"])
df.loc[idx_invalid_date, "date"] = rng.choice(bad_dates, len(idx_invalid_date))

# 3. Собственный тип повреждения: нереалистичные даты вне отчётного периода 2025 года
out_dates = np.array(["2099-12-31", "1999-01-01", "2030-05-15"])
df.loc[idx_out_of_range_date, "date"] = rng.choice(out_dates, len(idx_out_of_range_date))

# 4. Неположительное количество
bad_qtys = np.array(["0", "-1", "-5"])
df.loc[idx_bad_qty, "quantity"] = rng.choice(bad_qtys, len(idx_bad_qty))

# 5. Отрицательные цены
neg_prices = np.array(["-500", "-12000", "-1"])
df.loc[idx_neg_price, "price"] = rng.choice(neg_prices, len(idx_neg_price))

# 6. Нечисловые цены (не должны превращаться в 0)
bad_prices = np.array(["abc", "N/A", "нет_цены"])
df.loc[idx_bad_price, "price"] = rng.choice(bad_prices, len(idx_bad_price))

# 7. Необычные статусы
bad_statuses = np.array(["pending", "refunded", "error", "unknown"])
df.loc[idx_bad_status, "status"] = rng.choice(bad_statuses, len(idx_bad_status))

# 8. Шум форматирования на валидных строках (пробелы, регистр, запятая в цене)
df.loc[idx_noisy_format, "status"] = "  " + df.loc[idx_noisy_format, "status"].str.upper() + " "
df.loc[idx_noisy_format, "category"] = " " + df.loc[idx_noisy_format, "category"].str.lower() + "  "
df.loc[idx_noisy_format, "price"] = df.loc[idx_noisy_format, "price"] + ",00"

# 9. Дубликаты по sale_id (добавляем в конец таблицы)
duplicates_df = df.loc[idx_dup_source].copy()
corrupted_df = pd.concat([df, duplicates_df], ignore_index=True)

dst.parent.mkdir(parents=True, exist_ok=True)
corrupted_df.to_csv(dst, index=False)

in_place_corrupted = 300 + 300 + 300 + 350 + 300 + 350 + 250 + 350 + 150
total_affected = in_place_corrupted + len(duplicates_df)
print(
    f"Сохранено в {dst}: {len(corrupted_df)} строк "
    f"(повреждено на месте: {in_place_corrupted}, дублей добавлено: {len(duplicates_df)}, "
    f"итого дефектных: {total_affected}, доля: {total_affected / len(corrupted_df):.2%})"
)
