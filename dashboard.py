import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Аналитика магазина",
    layout="wide"
)

st.title("Аналитика интернет-магазина")
st.caption("Интерактивная панель для анализа продаж, фильтрации по категориям и товарам, а также выгрузки отчётов из базы данных shop.db.")

conn = sqlite3.connect("shop.db")

df = pd.read_sql_query(
    "SELECT * FROM sales",
    conn
)

conn.close()

df["revenue"] = df["price"] * df["quantity"]

with st.sidebar:
    st.header("Фильтры")
    st.caption("Выберите категории и товары для пересчёта показателей и графиков.")

    categories = sorted(df["category"].unique())

    selected = st.multiselect(
        "Выберите категории",
        categories,
        default=categories
    )

    filtered = df[df["category"].isin(selected)]

    products = sorted(df["product"].unique())

    selected_products = st.multiselect(
        "Выберите товары",
        products,
        default=products
    )

    filtered = filtered[filtered["product"].isin(selected_products)]

    st.divider()
    st.caption(f"Выбрано записей: {len(filtered)} из {len(df)}")

st.subheader("Ключевые показатели")
st.caption("Сводные метрики рассчитываются автоматически по выбранным в боковой панели фильтрам.")

avg_price = filtered["price"].mean() if not filtered.empty else 0

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Общая выручка",
        f'{filtered["revenue"].sum():,.0f} ₸',
        help="Суммарная выручка по отфильтрованным продажам (цена × количество)."
    )

with col2:
    st.metric(
        "Продано товаров",
        int(filtered["quantity"].sum()),
        help="Общее количество проданных единиц товара по текущей выборке."
    )

with col3:
    st.metric(
        "Количество записей",
        len(filtered),
        help="Число транзакций (строк) в отфильтрованной выборке."
    )

with col4:
    st.metric(
        "Средняя цена",
        f'{avg_price:,.0f} ₸',
        help="Среднее арифметическое цены товара по отфильтрованным записям."
    )

st.divider()

if not filtered.empty:
    st.subheader("Структура продаж по товарам и категориям")
    st.caption("Сравнение выручки отдельных товаров и распределение долей по товарным категориям.")

    col_left, col_right = st.columns(2)

    with col_left:
        chart = (
            filtered.groupby("product", as_index=False)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
        )

        fig = px.bar(
            chart,
            x="product",
            y="revenue",
            title="Выручка по товарам",
            labels={"product": "Товар", "revenue": "Выручка, ₸"}
        )
        fig.update_layout(xaxis_title="Товар", yaxis_title="Выручка, ₸")

        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        category_chart = (
            filtered.groupby("category", as_index=False)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
        )

        fig_pie = px.pie(
            category_chart,
            names="category",
            values="revenue",
            title="Доля выручки по категориям"
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")

        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Динамика продаж во времени")
    st.caption("Изменение суммарной выручки по датам продаж.")

    daily_chart = (
        filtered.groupby("sale_date", as_index=False)["revenue"]
        .sum()
        .sort_values("sale_date")
    )

    fig_line = px.line(
        daily_chart,
        x="sale_date",
        y="revenue",
        markers=True,
        title="Динамика выручки по датам",
        labels={"sale_date": "Дата", "revenue": "Выручка, ₸"}
    )
    fig_line.update_layout(xaxis_title="Дата", yaxis_title="Выручка, ₸")

    st.plotly_chart(fig_line, use_container_width=True)

    st.subheader("Детальная таблица продаж")
    st.caption("Все записи о продажах, соответствующие выбранным фильтрам.")
    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("ID", format="%d"),
            "product": st.column_config.TextColumn("Товар"),
            "category": st.column_config.TextColumn("Категория"),
            "price": st.column_config.NumberColumn("Цена, ₸", format="%d ₸"),
            "quantity": st.column_config.NumberColumn("Количество, шт.", format="%d"),
            "sale_date": st.column_config.TextColumn("Дата продажи"),
            "revenue": st.column_config.NumberColumn("Выручка, ₸", format="%d ₸"),
        }
    )
else:
    st.info("Нет данных для выбранных категорий. Выберите хотя бы одну категорию и один товар в боковой панели.")

st.divider()
st.subheader("Экспорт отчёта")
st.caption("Выгрузите текущую отфильтрованную таблицу продаж в формате CSV (с поддержкой кириллицы для Excel).")

csv = filtered.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    "Скачать CSV",
    csv,
    file_name="sales_report.csv",
    mime="text/csv"
)
