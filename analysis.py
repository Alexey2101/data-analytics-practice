from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sales = pd.read_csv('data/sales_100k.csv', parse_dates=['date'])
assert len(sales) == 100_000 and sales.sale_id.is_unique

# Проверка согласованности заказа и клиента/даты
assert sales.groupby('order_id')['customer_id'].nunique().max() == 1
assert sales.groupby('order_id')['date'].nunique().max() == 1

paid = sales.loc[sales.status.eq('paid')].copy()
paid['revenue'] = paid.price * paid.quantity

# Проверка исключения отменённых и возвращённых продаж
assert paid['status'].eq('paid').all()

by_month = paid.groupby(pd.Grouper(key='date', freq='MS')).agg(
    revenue=('revenue', 'sum'), rows=('sale_id', 'size')
)
assert by_month['revenue'].sum() == paid['revenue'].sum()

orders = paid.groupby('order_id', as_index=False).revenue.sum()

print('Выручка:', paid.revenue.sum(), 'Средний чек:', orders.revenue.mean())
print(by_month)

# Основные сводные показатели
return_share = sales['status'].eq('returned').mean()
cancel_share = sales['status'].eq('cancelled').mean()

print('\n=== Сводные показатели ===')
print(f'Строк всего: {len(sales):,} (оплаченных: {len(paid):,})')
print(f"Уникальных заказов всего: {sales['order_id'].nunique():,} (оплаченных: {paid['order_id'].nunique():,})")
print(f"Уникальных клиентов всего: {sales['customer_id'].nunique():,} (оплаченных: {paid['customer_id'].nunique():,})")
print(f'Доля возвратов: {return_share:.2%} | Доля отмен: {cancel_share:.2%}')
print(f"Общая выручка (paid): {paid['revenue'].sum():,.0f}")
print(f"Средний чек (paid): {orders['revenue'].mean():,.2f} | Медиана чека: {orders['revenue'].median():,.2f}")
print(
    'Перцентили чека (25%, 50%, 75%, 95%):',
    orders['revenue'].quantile([0.25, 0.5, 0.75, 0.95]).round(2).to_dict(),
)

# Сравнение первых 3 месяцев (январь-март) и последних 3 месяцев (октябрь-декабрь)
first_3 = by_month.iloc[:3]
last_3 = by_month.iloc[-3:]
first_rev = first_3['revenue'].sum()
last_rev = last_3['revenue'].sum()
diff_rev = last_rev - first_rev
pct_diff = (diff_rev / first_rev) * 100

print('\n=== Сравнение первых 3 и последних 3 месяцев ===')
print(f"Первые 3 месяца (Q1): выручка = {first_rev:,.0f}, строк = {first_3['rows'].sum():,}")
print(f"Последние 3 месяца (Q4): выручка = {last_rev:,.0f}, строк = {last_3['rows'].sum():,}")
print(f'Изменение Q4 к Q1: {diff_rev:+,.0f} ({pct_diff:+.2f}%)')

# Топ-10 товаров по выручке
top10_products = (
    paid.groupby(['product_id', 'category'], as_index=False)
    .agg(revenue=('revenue', 'sum'), quantity=('quantity', 'sum'), rows=('sale_id', 'size'))
    .sort_values('revenue', ascending=False)
    .head(10)
)
print('\n=== Топ-10 товаров по выручке ===')
print(top10_products.to_string(index=False))

# Доли категорий
cat_shares = (
    paid.groupby('category', as_index=False)
    .agg(revenue=('revenue', 'sum'), rows=('sale_id', 'size'))
    .sort_values('revenue', ascending=False)
)
cat_shares['share_pct'] = cat_shares['revenue'] / paid['revenue'].sum() * 100
print('\n=== Доли категорий ===')
print(cat_shares.to_string(index=False))

# Построение и сохранение графиков
charts_dir = Path('charts')
charts_dir.mkdir(exist_ok=True)

# 1. Помесячная динамика
plt.figure(figsize=(10, 4.5))
plt.plot(by_month.index.strftime('%Y-%m'), by_month['revenue'], marker='o', linewidth=2)
plt.title('Помесячная динамика выручки (2025)')
plt.xlabel('Месяц')
plt.ylabel('Выручка')
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(charts_dir / 'monthly_revenue.png', dpi=150)
plt.close()

# 2. Топ-10 товаров
plt.figure(figsize=(9, 5))
labels_top = [f"ID {pid} ({cat})" for pid, cat in zip(top10_products['product_id'], top10_products['category'])]
plt.barh(labels_top[::-1], top10_products['revenue'][::-1])
plt.title('Топ-10 товаров по выручке')
plt.xlabel('Выручка')
plt.ylabel('Товар')
plt.tight_layout()
plt.savefig(charts_dir / 'top10_products.png', dpi=150)
plt.close()

# 3. Доли категорий
plt.figure(figsize=(6, 6))
plt.pie(cat_shares['revenue'], labels=cat_shares['category'], autopct='%1.2f%%', startangle=90)
plt.title('Доли категорий в выручке')
plt.tight_layout()
plt.savefig(charts_dir / 'category_shares.png', dpi=150)
plt.close()

# 4. Распределение чеков
plt.figure(figsize=(9, 4.5))
plt.hist(orders['revenue'], bins=50, edgecolor='white')
plt.axvline(orders['revenue'].mean(), color='red', linestyle='--', label=f"Среднее: {orders['revenue'].mean():,.0f}")
plt.axvline(orders['revenue'].median(), color='green', linestyle='-', label=f"Медиана: {orders['revenue'].median():,.0f}")
plt.title('Распределение чеков заказов (paid)')
plt.xlabel('Сумма чека')
plt.ylabel('Количество заказов')
plt.legend()
plt.tight_layout()
plt.savefig(charts_dir / 'order_check_distribution.png', dpi=150)
plt.close()

print(f'\nГрафики сохранены в папку {charts_dir}/')
