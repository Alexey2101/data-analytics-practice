import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Индивидуальное условие: замените 42 на последние 4 цифры вашего студенческого номера
SEED = 42
CATEGORIES = np.array(['Электроника', 'Книги', 'Дом', 'Спорт'])
DATE_START = pd.Timestamp('2025-01-01')
DATE_DAYS = 365


def generate_sales_100k(seed: int = SEED, output_path: Path = Path('data/sales_100k.csv')) -> None:
    """Генерирует исходный датасет на 100 000 строк (день 6)."""
    rng = np.random.default_rng(seed)
    n = 100_000
    n_orders = 65_000
    n_customers = 12_000
    n_products = 200

    # Согласованность заказа: одному order_id соответствуют ровно один customer_id и одна дата
    order_id = rng.integers(1, n_orders + 1, n)
    order_customers = rng.integers(1, n_customers + 1, n_orders)
    order_dates = DATE_START + pd.to_timedelta(
        rng.integers(0, DATE_DAYS, n_orders),
        unit='D',
    )

    # Товары (product_id 1..200) и их привязка к категориям
    product_categories = np.repeat(CATEGORIES, n_products // len(CATEGORIES))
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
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


def validate_large_csv(csv_path: Path, expected_rows: int = 1_000_000, chunk_size: int = 50_000) -> dict:
    """Проверяет CSV на точное число строк, уникальность sale_id (1..N) и диапазон дат."""
    total_rows = 0
    paid_rows = 0
    paid_revenue = 0
    min_sale_id = None
    max_sale_id = None
    seen_sale_ids = set()
    min_date = None
    max_date = None

    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        chunk_len = len(chunk)
        total_rows += chunk_len

        sale_ids = chunk['sale_id']
        seen_sale_ids.update(sale_ids.tolist())
        c_min_id = int(sale_ids.min())
        c_max_id = int(sale_ids.max())
        min_sale_id = c_min_id if min_sale_id is None else min(min_sale_id, c_min_id)
        max_sale_id = c_max_id if max_sale_id is None else max(max_sale_id, c_max_id)

        c_min_date = str(chunk['date'].min())
        c_max_date = str(chunk['date'].max())
        min_date = c_min_date if min_date is None else min(min_date, c_min_date)
        max_date = c_max_date if max_date is None else max(max_date, c_max_date)

        paid_mask = chunk['status'] == 'paid'
        paid_rows += int(paid_mask.sum())
        if paid_mask.any():
            paid_chunk = chunk.loc[paid_mask]
            paid_revenue += int((paid_chunk['price'].astype('int64') * paid_chunk['quantity'].astype('int64')).sum())

    assert total_rows == expected_rows, f'Ожидалось {expected_rows} строк, получено {total_rows}'
    assert len(seen_sale_ids) == expected_rows, f'Уникальных sale_id: {len(seen_sale_ids)} != {expected_rows}'
    assert min_sale_id == 1 and max_sale_id == expected_rows, f'Диапазон sale_id: {min_sale_id}..{max_sale_id}'
    assert min_date >= '2025-01-01' and max_date <= '2025-12-31', f'Диапазон дат: {min_date}..{max_date}'

    return {
        'total_rows': total_rows,
        'unique_sale_ids': len(seen_sale_ids),
        'min_sale_id': min_sale_id,
        'max_sale_id': max_sale_id,
        'min_date': min_date,
        'max_date': max_date,
        'paid_rows': paid_rows,
        'paid_revenue': paid_revenue,
    }


def generate_sales_large(
    total_rows: int = 1_000_000,
    chunk_size: int = 50_000,
    seed: int = SEED,
    output_path: Path = Path('data/sales_1m.csv'),
    n_orders: int = 650_000,
    n_customers: int = 120_000,
    n_products: int = 200,
) -> dict:
    """Генерирует датасет на 1 000 000 строк пакетами по 50 000 с единым RNG."""
    rng = np.random.default_rng(seed)

    # Общие справочники заказов и товаров для сохранения согласованности между пакетами
    order_customers = rng.integers(1, n_customers + 1, n_orders)
    order_dates = (
        DATE_START + pd.to_timedelta(rng.integers(0, DATE_DAYS, n_orders), unit='D')
    ).strftime('%Y-%m-%d').to_numpy()
    product_categories = np.repeat(CATEGORIES, n_products // len(CATEGORIES))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    for chunk_idx, start in enumerate(range(0, total_rows, chunk_size)):
        end = min(start + chunk_size, total_rows)
        size = end - start

        order_id = rng.integers(1, n_orders + 1, size)
        product_id = rng.integers(1, n_products + 1, size)

        chunk_df = pd.DataFrame({
            'sale_id': np.arange(start + 1, end + 1, dtype=np.int64),
            'order_id': order_id,
            'customer_id': order_customers[order_id - 1],
            'product_id': product_id,
            'date': order_dates[order_id - 1],
            'category': product_categories[product_id - 1],
            'quantity': rng.integers(1, 6, size),
            'price': rng.integers(500, 60_001, size),
            'status': rng.choice(['paid', 'returned', 'cancelled'], size, p=[.90, .06, .04]),
        })

        chunk_df.to_csv(
            output_path,
            mode='w' if chunk_idx == 0 else 'a',
            header=(chunk_idx == 0),
            index=False,
        )

    stats = validate_large_csv(output_path, expected_rows=total_rows, chunk_size=chunk_size)
    print(
        f'Сгенерирован {output_path}: {stats["total_rows"]} строк | '
        f'sale_id: {stats["min_sale_id"]}..{stats["max_sale_id"]} | '
        f'даты: {stats["min_date"]}..{stats["max_date"]} | '
        f'paid выручка CSV: {stats["paid_revenue"]}'
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description='Генератор синтетических продаж.')
    parser.add_argument(
        '--million',
        action='store_true',
        help='Сгенерировать data/sales_1m.csv (1 000 000 строк пакетами по 50 000).',
    )
    args = parser.parse_args()

    if args.million:
        generate_sales_large()
    else:
        generate_sales_100k()


if __name__ == '__main__':
    main()
