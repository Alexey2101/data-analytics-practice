import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Аналитика продаж и сегментация",
    layout="wide",
)

CLEAN_SALES_PATH = Path("data/clean/sales.csv")
RAW_FALLBACK_PATH = Path("data/sales_100k.csv")
REPORT_PATH = Path("data/clean/cleaning_report.json")
SEGMENTS_PATH = Path("data/clean/customer_segments.csv")
SEGMENT_RULES_PATH = Path("data/clean/segment_rules.csv")


@st.cache_data
def load_sales() -> tuple[pd.DataFrame, str]:
    src = CLEAN_SALES_PATH if CLEAN_SALES_PATH.exists() else RAW_FALLBACK_PATH
    df = pd.read_csv(src, parse_dates=["date"])
    df["revenue"] = df["price"] * df["quantity"]
    if SEGMENTS_PATH.exists():
        seg_map = pd.read_csv(SEGMENTS_PATH, usecols=["customer_id", "segment"])
        df = df.merge(seg_map, on="customer_id", how="left")
        df["segment"] = df["segment"].fillna("Без оплат")
    return df, str(src)


@st.cache_data
def load_cleaning_report() -> dict | None:
    if REPORT_PATH.exists():
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_customer_segments() -> pd.DataFrame | None:
    if SEGMENTS_PATH.exists():
        return pd.read_csv(SEGMENTS_PATH)
    return None


@st.cache_data
def load_segment_rules() -> pd.DataFrame | None:
    if SEGMENT_RULES_PATH.exists():
        return pd.read_csv(SEGMENT_RULES_PATH)
    return None


sales, data_source = load_sales()
report = load_cleaning_report()
customer_segments = load_customer_segments()
segment_rules = load_segment_rules()

st.title("Аналитика продаж интернет-магазина")
st.caption(
    f"Источник данных: `{data_source}`. Все агрегаты выручки строятся по статусу `paid`, "
    "сегменты загружаются из предрасчитанного файла `customer_segments.csv` без отображения личных данных."
)

# Блок качества данных: доля отклонённых строк и ссылка на обезличенный отчёт
if report is not None:
    rejected_share = report.get("rejected_share", 0.0)
    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    q_col1.metric(
        "Доля отклонённых строк",
        f"{rejected_share:.2%}",
        help="Суммарная доля дубликатов и строк карантина от общего числа входных строк.",
    )
    q_col2.metric("Входных строк", f"{report['input_rows']:,}")
    q_col3.metric("Чистых строк", f"{report['clean_rows']:,}")
    q_col4.metric(
        "Отклонено (дубли + карантин)",
        f"{report['rejected_rows']:,}",
        help=f"Дубликаты: {report['duplicate_rows']:,}, карантин: {report['quarantine_rows']:,}",
    )
    st.markdown("📄 [Перейти к отчёту об очистке без личных данных](#cleaning-report)")
    st.divider()

min_date = sales["date"].min().date()
max_date = sales["date"].max().date()
categories = sorted(sales["category"].unique())
has_segments = "segment" in sales.columns
segments_list = sorted(sales["segment"].unique()) if has_segments else []

with st.sidebar:
    st.header("Навигация")
    st.page_link("dashboard.py", label="Аналитика и сегментация", icon="📊")
    st.page_link("pages/1_Прогноз_выручки.py", label="Прогноз выручки (1-day-ahead)", icon="📈")
    st.divider()
    st.header("Фильтры")
    date_range = st.date_input(
        "Выберите период",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    selected_categories = st.multiselect(
        "Выберите категории",
        options=categories,
        default=categories,
    )
    if has_segments:
        selected_segments = st.multiselect(
            "Выберите сегменты клиентов",
            options=segments_list,
            default=segments_list,
            help="Сегменты загружены из data/clean/customer_segments.csv (результат segment.py).",
        )
    else:
        selected_segments = []

if isinstance(date_range, (list, tuple)):
    if len(date_range) == 2:
        start_date, end_date = date_range
    elif len(date_range) == 1:
        start_date = end_date = date_range[0]
    else:
        start_date, end_date = min_date, max_date
else:
    start_date = end_date = date_range

mask = (
    (sales["date"].dt.date >= start_date)
    & (sales["date"].dt.date <= end_date)
    & (sales["category"].isin(selected_categories))
)
if has_segments:
    mask = mask & (sales["segment"].isin(selected_segments))

filtered = sales.loc[mask]
paid = filtered.loc[filtered["status"].eq("paid")]

st.subheader("Ключевые показатели")

if filtered.empty:
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Строк", "0")
    col2.metric("Уникальных заказов", "0")
    col3.metric("Уникальных клиентов", "0")
    col4.metric("Доля возвратов", "0.00%")
    col5.metric("Общая выручка (paid)", "0")
    col6.metric("Средний чек (paid)", "0")
    st.info("Нет данных для выбранного периода, категорий и сегментов. Измените параметры фильтрации.")
else:
    return_share = filtered["status"].eq("returned").mean()
    total_revenue = paid["revenue"].sum()
    orders_paid = paid.groupby("order_id")["revenue"].sum() if not paid.empty else pd.Series(dtype=float)
    avg_check = orders_paid.mean() if not orders_paid.empty else 0.0

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Строк", f"{len(filtered):,}")
    col2.metric("Уникальных заказов", f"{filtered['order_id'].nunique():,}")
    col3.metric("Уникальных клиентов", f"{filtered['customer_id'].nunique():,}")
    col4.metric("Доля возвратов", f"{return_share:.2%}")
    col5.metric("Общая выручка (paid)", f"{total_revenue:,.0f}")
    col6.metric("Средний чек (paid)", f"{avg_check:,.0f}")

    if paid.empty:
        st.warning("В выбранной выборке отсутствуют оплаченные заказы (status='paid').")
    else:
        st.divider()
        st.subheader("Помесячная динамика и доли категорий")
        col_left, col_right = st.columns([2, 1])

        with col_left:
            by_month = (
                paid.groupby(pd.Grouper(key="date", freq="MS"), as_index=False)
                .agg(revenue=("revenue", "sum"), rows=("sale_id", "size"))
                .sort_values("date")
            )
            fig_month = px.line(
                by_month,
                x="date",
                y="revenue",
                markers=True,
                title="Помесячная динамика выручки (paid)",
                labels={"date": "Месяц", "revenue": "Выручка"},
            )
            st.plotly_chart(fig_month, use_container_width=True)

        with col_right:
            cat_shares = (
                paid.groupby("category", as_index=False)["revenue"]
                .sum()
                .sort_values("revenue", ascending=False)
            )
            fig_pie = px.pie(
                cat_shares,
                names="category",
                values="revenue",
                title="Доли категорий в выручке",
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("Топ-10 товаров и распределение чеков")
        col_top, col_hist = st.columns(2)

        with col_top:
            top10 = (
                paid.groupby(["product_id", "category"], as_index=False)["revenue"]
                .sum()
                .nlargest(10, "revenue")
            )
            top10["product_label"] = "ID " + top10["product_id"].astype(str) + " (" + top10["category"] + ")"
            fig_top = px.bar(
                top10.sort_values("revenue"),
                x="revenue",
                y="product_label",
                orientation="h",
                title="Топ-10 товаров по выручке",
                labels={"revenue": "Выручка", "product_label": "Товар"},
            )
            st.plotly_chart(fig_top, use_container_width=True)

        with col_hist:
            fig_hist = px.histogram(
                orders_paid.reset_index(name="revenue"),
                x="revenue",
                nbins=40,
                title="Распределение чеков заказов (paid)",
                labels={"revenue": "Сумма чека", "count": "Количество заказов"},
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        # Предпросмотр без столбца customer_id (без отображения личных данных)
        preview_cols = [c for c in filtered.columns if c != "customer_id"]
        st.subheader("Предпросмотр очищенных продаж (первые 500 строк, без customer_id)")
        st.dataframe(filtered[preview_cols].head(500), use_container_width=True, hide_index=True)

# Раздел RFM-сегментации (использует предрасчитанные файлы без повторного подсчёта вручную)
if customer_segments is not None:
    st.divider()
    st.subheader("RFM-сегментация клиентов")
    seg_filtered = customer_segments[customer_segments["segment"].isin(selected_segments)]
    if seg_filtered.empty:
        st.info("Нет клиентов в выбранных сегментах.")
    else:
        seg_col1, seg_col2 = st.columns(2)
        with seg_col1:
            seg_agg = (
                seg_filtered.groupby("segment", as_index=False)
                .agg(customers=("segment", "size"), revenue=("monetary", "sum"))
                .sort_values("revenue", ascending=False)
            )
            fig_seg = px.bar(
                seg_agg,
                x="segment",
                y="revenue",
                text="customers",
                title="Выручка и число клиентов по сегментам",
                labels={"segment": "Сегмент", "revenue": "Выручка (Monetary)", "customers": "Клиентов"},
            )
            st.plotly_chart(fig_seg, use_container_width=True)

        with seg_col2:
            fig_rm = px.scatter(
                seg_filtered,
                x="recency",
                y="monetary",
                color="segment",
                opacity=0.45,
                title="Recency — Monetary по выбранным сегментам",
                labels={"recency": "Recency (дней)", "monetary": "Monetary (выручка)", "segment": "Сегмент"},
            )
            st.plotly_chart(fig_rm, use_container_width=True)

    if segment_rules is not None:
        with st.expander("Таблица правил сегментации"):
            st.dataframe(segment_rules, use_container_width=True, hide_index=True)

st.divider()
export_cols = [c for c in filtered.columns if c != "customer_id"]
csv_bytes = filtered[export_cols].head(50_000).to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Скачать выборку (CSV без личных данных, до 50 000 строк)",
    csv_bytes,
    file_name="sales_filtered.csv",
    mime="text/csv",
    disabled=filtered.empty,
)

# Секция отчёта об очистке (без персональных данных)
st.divider()
st.markdown('<a id="cleaning-report"></a>', unsafe_allow_html=True)
st.subheader("Отчёт об очистке данных (без личных данных)")

if report is not None:
    st.caption(
        f"Файл отчёта: `{REPORT_PATH}` | "
        f"Равенство `input = clean + duplicates + quarantine`: `{report['balance_check']}` "
        f"({report['input_rows']:,} = {report['clean_rows']:,} + {report['duplicate_rows']:,} + {report['quarantine_rows']:,})"
    )

    reasons_rows = [
        {"Исход": "Карантин", "Причина": reason, "Количество строк": cnt}
        for reason, cnt in report.get("quarantine_reasons", {}).items()
    ] + [
        {"Исход": "Дубль", "Причина": reason, "Количество строк": cnt}
        for reason, cnt in report.get("duplicate_reasons", {}).items()
    ]
    st.dataframe(pd.DataFrame(reasons_rows), use_container_width=True, hide_index=True)

    st.download_button(
        "Скачать JSON-отчёт об очистке (без личных данных)",
        json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="cleaning_report.json",
        mime="application/json",
    )
else:
    st.info("Отчёт об очистке (`data/clean/cleaning_report.json`) пока не сформирован. Запустите `python clean_sales.py`.")
