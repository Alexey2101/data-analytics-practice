import os
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt


# Подключение к базе данных shop.db и загрузка таблицы sales
conn = sqlite3.connect("shop.db")
df = pd.read_sql_query("SELECT * FROM sales", conn)
conn.close()

# Расчёт выручки по каждой записи
df["revenue"] = df["price"] * df["quantity"]

# Папка для сохранения графиков
charts_dir = "charts"
os.makedirs(charts_dir, exist_ok=True)


# 1. Поиск пропусков
print("=== 1. Проверка на пропуски ===")
print(df.isna().sum())


# 2. Поиск дубликатов
print("\n=== 2. Проверка на дубликаты ===")
print(df.duplicated().sum())

columns = [
    "product",
    "category",
    "price",
    "quantity",
    "sale_date"
]

print(df.duplicated(subset=columns).sum())

# Совпадения не удаляем автоматически: одинаковые продажи могут быть настоящими
# (например, разные покупатели могли купить один и тот же товар по той же цене и в том же количестве в один день).


# 3. Среднее значение и медиана
print("\n=== 3. Среднее значение и медиана ===")
print("Средняя цена:", df["price"].mean())

print("Медиана:", df["price"].median())


# 4. Исследование выбросов
print("\n=== 4. Исследование влияния выброса (15 000 000 тенге) ===")
df_backup = df.copy()

print("До добавления выброса:")
print("Средняя цена:", df["price"].mean())
print("Медиана:", df["price"].median())

outlier_row = pd.DataFrame([{
    "id": -1,
    "product": "Тестовый выброс",
    "category": "Тест",
    "price": 15000000,
    "quantity": 1,
    "sale_date": df["sale_date"].iloc[0],
    "revenue": 15000000
}])
df = pd.concat([df, outlier_row], ignore_index=True)

print("\nПосле добавления выброса (15 000 000 тенге):")
print("Средняя цена:", df["price"].mean())
print("Медиана:", df["price"].median())

# Удаляем только добавленную тестовую запись
df = df[df["id"] != -1].reset_index(drop=True)
print(f"\nТестовая запись удалена. Текущее число строк: {len(df)} (в резервной копии: {len(df_backup)})")


# 5. Общие показатели и группировка по категориям
print("\n=== 5. Общие показатели продаж ===")
total_revenue = df["revenue"].sum()
total_quantity = int(df["quantity"].sum())
print(f"Общая выручка: {total_revenue:,.0f} тенге")
print(f"Всего продано товаров: {total_quantity} шт.")

print("\n=== 6. Группировка по категориям ===")
by_category = (
    df.groupby("category")[["quantity", "revenue"]]
    .sum()
    .sort_values("revenue", ascending=False)
)
print(by_category)

plt.figure()
by_category["revenue"].plot(kind="bar")
plt.title("Выручка по категориям")
plt.xlabel("Категория")
plt.ylabel("Выручка, тенге")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "category_revenue.png"), dpi=150)
plt.show()
plt.close()


# 7. Анализ продаж по датам и линейный график
print("\n=== 7. Выручка по датам ===")
df["sale_date"] = pd.to_datetime(df["sale_date"])

daily = df.groupby("sale_date")["revenue"].sum()

print(daily)

plt.figure()
daily.plot(
    kind="line",
    marker="o"
)

plt.title("Динамика продаж")
plt.xlabel("Дата")
plt.ylabel("Выручка, тенге")

plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "daily_revenue.png"), dpi=150)
plt.show()
plt.close()


# 8. День с максимальной и минимальной выручкой
print("\n=== 8. Экстремумы выручки по дням ===")
max_day = daily.idxmax()
max_revenue = daily.max()
min_day = daily.idxmin()
min_revenue = daily.min()
print(f"День с максимальной выручкой: {max_day.strftime('%Y-%m-%d')} ({max_revenue:,.0f} тенге)")
print(f"День с минимальной выручкой: {min_day.strftime('%Y-%m-%d')} ({min_revenue:,.0f} тенге)")


# 9. Количество проданных товаров по дням
print("\n=== 9. Количество проданных товаров по дням ===")
daily_quantity = df.groupby("sale_date")["quantity"].sum()
print(daily_quantity)

plt.figure()
daily_quantity.plot(
    kind="line",
    marker="o"
)

plt.title("Количество проданных товаров по дням")
plt.xlabel("Дата")
plt.ylabel("Количество, шт.")

plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "daily_quantity.png"), dpi=150)
plt.show()
plt.close()

print(f"\nГрафики сохранены в папку '{charts_dir}/'.")
