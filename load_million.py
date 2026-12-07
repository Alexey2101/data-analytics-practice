import argparse
import json
import sqlite3
import statistics
import time
from pathlib import Path

import pandas as pd

from generate_sales import SEED, generate_sales_large, validate_large_csv

CSV_PATH = Path('data/sales_1m.csv')
DB_PATH = Path('data/shop_large.db')
REPORT_PATH = Path('data/large_benchmark.json')
CHUNK_SIZE = 50_000
RUNS = 5

# Индивидуальное условие: seed дня 6 (42) и свой 7-дневный период для второго запроса
PERIOD_7D_START = '2025-10-13'
PERIOD_7D_END = '2025-10-19'

QUERY_1 = """
SELECT category, SUM(price * quantity) AS revenue
FROM sales_large
WHERE status = 'paid' AND date >= '2025-07-01'
GROUP BY category ORDER BY revenue DESC;
""".strip()

QUERY_2 = f"""
SELECT category, COUNT(*) AS rows_count, SUM(price * quantity) AS revenue
FROM sales_large
WHERE status = 'returned' AND date >= '{PERIOD_7D_START}' AND date <= '{PERIOD_7D_END}'
GROUP BY category ORDER BY revenue DESC;
""".strip()

INDEX_SQL = 'CREATE INDEX idx_sales_status_date ON sales_large(status, date);'


def get_query_plan(con: sqlite3.Connection, sql: str) -> list[str]:
    """Возвращает строки EXPLAIN QUERY PLAN для SQL-запроса."""
    rows = con.execute(f'EXPLAIN QUERY PLAN {sql}').fetchall()
    return [f'{row[0]}|{row[1]}|{row[2]}|{row[3]}' for row in rows]


def benchmark_query(con: sqlite3.Connection, sql: str, runs: int = RUNS) -> dict:
    """Замеряет N запусков запроса и возвращает времена, медиану, план и результат."""
    plan = get_query_plan(con, sql)
    times_ms: list[float] = []
    last_rows = None

    for _ in range(runs):
        t0 = time.perf_counter()
        rows = con.execute(sql).fetchall()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(round(elapsed_ms, 3))
        if last_rows is None:
            last_rows = rows
        else:
            assert rows == last_rows, 'Несовпадение результатов между повторными запусками!'

    return {
        'plan': plan,
        'times_ms': times_ms,
        'median_ms': round(statistics.median(times_ms), 3),
        'rows': [list(r) for r in (last_rows or [])],
    }


def load_csv_to_sqlite(csv_path: Path, db_path: Path, chunk_size: int = CHUNK_SIZE) -> tuple[int, float]:
    """Загружает CSV пакетами в отдельную базу SQLite и возвращает (число строк, время в мс)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with sqlite3.connect(db_path) as con:
        con.execute('DROP TABLE IF EXISTS sales_large')
        con.execute('VACUUM')
        for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
            chunk.to_sql('sales_large', con, if_exists='append', index=False)
        con.commit()
        count = con.execute('SELECT COUNT(*) FROM sales_large').fetchone()[0]
    load_ms = (time.perf_counter() - t0) * 1000.0
    return int(count), round(load_ms, 3)


def run_pipeline(regenerate_csv: bool = False) -> dict:
    """Выполняет генерацию/проверку CSV, загрузку в SQLite, сверку и бенчмарки."""
    Path('data').mkdir(exist_ok=True)

    if regenerate_csv or not CSV_PATH.exists():
        csv_stats = generate_sales_large(
            total_rows=1_000_000,
            chunk_size=CHUNK_SIZE,
            seed=SEED,
            output_path=CSV_PATH,
        )
    else:
        csv_stats = validate_large_csv(CSV_PATH, expected_rows=1_000_000, chunk_size=CHUNK_SIZE)

    sql_count, load_ms = load_csv_to_sqlite(CSV_PATH, DB_PATH, chunk_size=CHUNK_SIZE)
    print('Строк:', sql_count)

    with sqlite3.connect(DB_PATH) as con:
        sql_paid_count, sql_paid_revenue = con.execute(
            "SELECT COUNT(*), SUM(price * quantity) FROM sales_large WHERE status = 'paid'"
        ).fetchone()
        sql_min_id, sql_max_id, sql_unique_ids = con.execute(
            'SELECT MIN(sale_id), MAX(sale_id), COUNT(DISTINCT sale_id) FROM sales_large'
        ).fetchone()
        sql_min_date, sql_max_date = con.execute(
            'SELECT MIN(date), MAX(date) FROM sales_large'
        ).fetchone()

        assert sql_count == csv_stats['total_rows'], f'COUNT mismatch: {sql_count} != {csv_stats["total_rows"]}'
        assert int(sql_paid_count) == csv_stats['paid_rows'], 'Paid count mismatch'
        assert int(sql_paid_revenue) == csv_stats['paid_revenue'], 'Paid revenue mismatch'
        assert int(sql_unique_ids) == 1_000_000 and int(sql_min_id) == 1 and int(sql_max_id) == 1_000_000
        assert sql_min_date == csv_stats['min_date'] and sql_max_date == csv_stats['max_date']

        # Селективность фильтров
        q1_match_rows = int(
            con.execute(
                "SELECT COUNT(*) FROM sales_large WHERE status = 'paid' AND date >= '2025-07-01'"
            ).fetchone()[0]
        )
        q2_match_rows = int(
            con.execute(
                f"SELECT COUNT(*) FROM sales_large WHERE status = 'returned' "
                f"AND date >= '{PERIOD_7D_START}' AND date <= '{PERIOD_7D_END}'"
            ).fetchone()[0]
        )

    size_before_bytes = DB_PATH.stat().st_size

    with sqlite3.connect(DB_PATH) as con:
        q1_before = benchmark_query(con, QUERY_1, runs=RUNS)
        q2_before = benchmark_query(con, QUERY_2, runs=RUNS)

        t_idx = time.perf_counter()
        con.execute(INDEX_SQL)
        con.commit()
        index_build_ms = round((time.perf_counter() - t_idx) * 1000.0, 3)

    size_after_bytes = DB_PATH.stat().st_size

    with sqlite3.connect(DB_PATH) as con:
        q1_after = benchmark_query(con, QUERY_1, runs=RUNS)
        q2_after = benchmark_query(con, QUERY_2, runs=RUNS)

    assert q1_before['rows'] == q1_after['rows'], 'Результаты Запроса 1 до и после индекса не совпадают!'
    assert q2_before['rows'] == q2_after['rows'], 'Результаты Запроса 2 до и после индекса не совпадают!'

    report = {
        'seed': SEED,
        'period_7d': {'start': PERIOD_7D_START, 'end': PERIOD_7D_END},
        'csv_stats': csv_stats,
        'sqlite_verification': {
            'total_rows': sql_count,
            'paid_rows': int(sql_paid_count),
            'paid_revenue': int(sql_paid_revenue),
            'min_sale_id': int(sql_min_id),
            'max_sale_id': int(sql_max_id),
            'unique_sale_ids': int(sql_unique_ids),
            'min_date': sql_min_date,
            'max_date': sql_max_date,
            'matches_csv': True,
        },
        'load_time_ms': load_ms,
        'index_build_time_ms': index_build_ms,
        'db_size_bytes': {
            'before_index': size_before_bytes,
            'after_index': size_after_bytes,
            'delta_bytes': size_after_bytes - size_before_bytes,
            'before_mb': round(size_before_bytes / (1024 * 1024), 2),
            'after_mb': round(size_after_bytes / (1024 * 1024), 2),
        },
        'query_1': {
            'sql': QUERY_1,
            'matching_rows': q1_match_rows,
            'selectivity_pct': round(q1_match_rows / sql_count * 100, 3),
            'before_index': q1_before,
            'after_index': q1_after,
            'results_match': q1_before['rows'] == q1_after['rows'],
            'speedup_ratio': round(q1_before['median_ms'] / q1_after['median_ms'], 2),
        },
        'query_2': {
            'sql': QUERY_2,
            'matching_rows': q2_match_rows,
            'selectivity_pct': round(q2_match_rows / sql_count * 100, 3),
            'before_index': q2_before,
            'after_index': q2_after,
            'results_match': q2_before['rows'] == q2_after['rows'],
            'speedup_ratio': round(q2_before['median_ms'] / q2_after['median_ms'], 2),
        },
    }

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print_summary(report)
    return report


def print_summary(report: dict) -> None:
    """Печатает сводку сверки и замеров производительности."""
    v = report['sqlite_verification']
    s = report['db_size_bytes']
    print('\n=== СВЕРКА CSV И SQLITE ===')
    print(f"Строк CSV/SQL: {report['csv_stats']['total_rows']} / {v['total_rows']} (OK)")
    print(f"Paid строк CSV/SQL: {report['csv_stats']['paid_rows']} / {v['paid_rows']} (OK)")
    print(f"Paid выручка CSV/SQL: {report['csv_stats']['paid_revenue']} / {v['paid_revenue']} (OK)")
    print(f"Диапазон дат: {v['min_date']} .. {v['max_date']}")
    print(f"Время загрузки в SQLite: {report['load_time_ms']} мс | Создание индекса: {report['index_build_time_ms']} мс")
    print(f"Размер БД: до индекса {s['before_mb']} МБ ({s['before_index']} Б) -> после {s['after_mb']} МБ ({s['after_index']} Б)")

    for label, key in [('ЗАПРОС 1 (status=paid, date>=2025-07-01)', 'query_1'), ('ЗАПРОС 2 (status=returned, 7 дней)', 'query_2')]:
        q = report[key]
        print(f'\n=== {label} ===')
        print(f"Селективность: {q['matching_rows']} строк ({q['selectivity_pct']}%) | Совпадение результатов: {q['results_match']}")
        print(f"План ДО индекса:   {q['before_index']['plan']}")
        print(f"Времена ДО (мс):   {q['before_index']['times_ms']} | Медиана: {q['before_index']['median_ms']} мс")
        print(f"План ПОСЛЕ индекса:{q['after_index']['plan']}")
        print(f"Времена ПОСЛЕ (мс):{q['after_index']['times_ms']} | Медиана: {q['after_index']['median_ms']} мс")
        print(f"Ускорение (до/после): {q['speedup_ratio']}x")
        print(f"Результат: {q['after_index']['rows']}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Загрузка 1 млн строк в SQLite и бенчмарк индексов.')
    parser.add_argument(
        '--generate',
        action='store_true',
        help='Перегенерировать data/sales_1m.csv перед загрузкой.',
    )
    args = parser.parse_args()
    run_pipeline(regenerate_csv=args.generate)


if __name__ == '__main__':
    main()
