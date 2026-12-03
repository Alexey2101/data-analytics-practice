import numpy as np
import pandas as pd
from pathlib import Path

# Индивидуальное условие: замените 42 на последние 4 цифры вашего студенческого номера
SEED = 42

rng = np.random.default_rng(SEED)
n = 100_000
n_orders = 65_000
n_customers = 12_000
n_products = 200

categories = np.array(['Электроника', 'Книги', 'Дом', 'Спорт'])

# Согласованность заказа: одному order_id соответствуют ровно один customer_id и одна дата
order_id = rng.integers(1, n_orders + 1, n)
order_customers = rng.integers(1, n_customers + 1, n_orders)
order_dates = pd.Timestamp('2025-01-01') + pd.to_timedelta(
    rng.integers(0, 365, n_orders),
    unit='D',
)

# Товары (product_id 1..200) и их привязка к категориям
product_categories = np.repeat(categories, n_products // len(categories))
product_id = rng.integers(1, n_products + 1, n)

df = pd.DataFrame({
    'sale_id': np.arange(1, n + 1),
    'order_id': order_id,
    'customer_id': order_customers[order_id - 1],
    'product_id': product_id,
    'date': order_dates[order_id - 1],
    'category': product_categories[product_id - 1],
    'quantity': rng.integers(1, 6, n),
    'price': rng.integers(500, 60_001, n),
    'status': rng.choice(['paid', 'returned', 'cancelled'], n, p=[.90, .06, .04]),
})

Path('data').mkdir(exist_ok=True)
output_path = Path('data/sales_100k.csv')
df.to_csv(output_path, index=False)

assert len(df) == 100_000
assert df['sale_id'].is_unique
assert df.groupby('order_id')['customer_id'].nunique().max() == 1
assert df.groupby('order_id')['date'].nunique().max() == 1

print(df.shape, df.isna().sum().to_dict())
print(
    'Уникальных заказов:', df['order_id'].nunique(),
    '| Уникальных клиентов:', df['customer_id'].nunique(),
    '| Уникальных товаров:', df['product_id'].nunique(),
)
