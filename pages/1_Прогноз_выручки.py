import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Прогноз выручки (1-day-ahead)",
    layout="wide",
)

with st.sidebar:
    st.header("Навигация")
    st.page_link("dashboard.py", label="Аналитика и сегментация", icon="📊")
    st.page_link("pages/1_Прогноз_выручки.py", label="Прогноз выручки (1-day-ahead)", icon="📈")

CLEAN_SALES_PATH = Path("data/clean/sales.csv")
FORECAST_CSV_PATH = Path("data/clean/forecast_comparison.csv")
FORECAST_SUMMARY_PATH = Path("data/clean/forecast_summary.json")

WEEKDAY_RU = {0: "Пн", 1: "Вт", 2: "Ср", 3: "Чт", 4: "Пт", 5: "Сб", 6: "Вс"}
MONTH_RU = {
    1: "Янв", 2: "Фев", 3: "Мар", 4: "Апр", 5: "Май", 6: "Июн",
    7: "Июл", 8: "Авг", 9: "Сен", 10: "Окт", 11: "Ноя", 12: "Дек",
}


@st.cache_data
def load_daily_revenue() -> pd.Series:
    df = pd.read_csv(CLEAN_SALES_PATH, parse_dates=["date"])
    df = df.loc[df["status"].eq("paid")].copy()
    df["revenue"] = df["price"] * df["quantity"]
    daily = df.groupby(df["date"].dt.normalize())["revenue"].sum().asfreq("D", fill_value=0)
    daily.name = "revenue"
    return daily


@st.cache_data
def load_forecast_table() -> pd.DataFrame | None:
    if FORECAST_CSV_PATH.exists():
        return pd.read_csv(FORECAST_CSV_PATH, parse_dates=["date"])
    return None


@st.cache_data
def load_forecast_summary() -> dict | None:
    if FORECAST_SUMMARY_PATH.exists():
        with open(FORECAST_SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


st.title("Прогноз ежедневной выручки (1-day-ahead)")
st.caption(
    "Сценарий прогнозирования: **однодневный скользящий прогноз** с ежедневным обновлением фактическими наблюдениями "
    "(без утечки текущего/будущего дня и без выдачи 30-дневного прогноза из одной точки за однодневный)."
)

st.warning(
    "⚠️ **Предупреждение о синтетических данных:** исходный датасет сгенерирован синтетически "
    "(`SEED = 42`, день 6) с равномерным распределением дат по 2025 году. "
    "Реальная недельная и месячная сезонность отсутствует, а наблюдаемые колебания обусловлены случайным разбросом "
    "и разным числом дней в месяцах. Прогнозы отражают лишь базовый уровень синтетического генератора и не предназначены "
    "для реального бизнес-планирования.",
    icon="⚠️",
)

forecast_df = load_forecast_table()
summary = load_forecast_summary()

if forecast_df is None or summary is None:
    st.error("Файлы прогноза (`data/clean/forecast_comparison.csv`, `data/clean/forecast_summary.json`) не найдены. Запустите `python forecast.py`.")
    st.stop()

daily = load_daily_revenue()

# Воспроизводим MAE напрямую из сохранённого CSV
mae_baseline = float(np.mean(np.abs(forecast_df["actual"] - forecast_df["pred_baseline_shift7"])))
mae_rolling7 = float(np.mean(np.abs(forecast_df["actual"] - forecast_df["pred_rolling_7"])))
mae_rolling14 = float(np.mean(np.abs(forecast_df["actual"] - forecast_df["pred_rolling_14"])))

st.subheader("Сравнение моделей по MAE на последних 30 днях")
m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "MAE Baseline shift(7)",
    f"{mae_baseline:,.2f}",
    help="Тот же день недели 7 дней назад: daily.shift(7).",
)
m2.metric(
    "MAE Rolling 7 дней",
    f"{mae_rolling7:,.2f}",
    delta=f"-{summary['improvement_rolling7_vs_baseline_pct']:.2f}% к baseline",
    delta_color="normal",
    help="Среднее за 7 предыдущих дней без утечки: daily.shift(1).rolling(7).mean().",
)
m3.metric(
    "MAE Rolling 14 дней (инд. условие)",
    f"{mae_rolling14:,.2f}",
    delta=f"-{summary['improvement_rolling14_vs_rolling7_pct']:.2f}% к 7д",
    delta_color="normal",
    help="Сравнение окна 7 и 14 дней: daily.shift(1).rolling(14).mean().",
)
m4.metric(
    f"Прогноз на {summary['next_day']} (лучшая модель)",
    f"{summary['next_day_predictions'][summary['selected_model_all']]:,.0f}",
    help="Выбрана модель с наименьшим тестовым MAE (1-day-ahead, не 30-дневный прогноз).",
)

# Блок прогноза следующего дня
with st.expander(f"Прогноз на один следующий день ({summary['next_day']}) — детали выбора модели", expanded=True):
    next_rows = pd.DataFrame([
        {
            "Модель": "Baseline: shift(7)",
            "Формула": "Значение за 7 дней до прогнозируемого дня",
            "Тестовый MAE (30 дн.)": mae_baseline,
            f"Прогноз на {summary['next_day']}": summary["next_day_predictions"]["baseline_shift7"],
            "Статус": "Базовая",
        },
        {
            "Модель": "Rolling 7 дней",
            "Формула": "shift(1).rolling(7).mean()",
            "Тестовый MAE (30 дн.)": mae_rolling7,
            f"Прогноз на {summary['next_day']}": summary["next_day_predictions"]["rolling_7"],
            "Статус": "Лучшая среди 2 базовых" if summary["selected_model_two"] == "rolling_7" else "Уступает",
        },
        {
            "Модель": "Rolling 14 дней (инд. условие)",
            "Формула": "shift(1).rolling(14).mean()",
            "Тестовый MAE (30 дн.)": mae_rolling14,
            f"Прогноз на {summary['next_day']}": summary["next_day_predictions"]["rolling_14"],
            "Статус": "Лучшая среди всех (min MAE)" if summary["selected_model_all"] == "rolling_14" else "Сравнение",
        },
    ])
    st.dataframe(
        next_rows.style.format({
            "Тестовый MAE (30 дн.)": "{:,.2f}",
            f"Прогноз на {summary['next_day']}": "{:,.2f}",
        }),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Проверка воспроизводимости: длина теста = `{len(forecast_df)}` дней, "
        f"пропусков (NaN) в прогнозах = `{int(forecast_df[['pred_baseline_shift7', 'pred_rolling_7', 'pred_rolling_14']].isna().sum().sum())}`, "
        f"SEED дня 6 = `{summary['seed']}`."
    )

st.divider()
st.subheader("Факт и однодневные прогнозы на тестовом участке (30 дней)")

show_train_context = st.checkbox("Показать последние 14 дней train для контекста", value=True)

fig = go.Figure()
if show_train_context:
    train_ctx = daily.iloc[-44:-30]
    fig.add_trace(
        go.Scatter(
            x=train_ctx.index,
            y=train_ctx.values,
            mode="lines",
            name="Train (последние 14 дней)",
            line=dict(color="#9e9e9e", dash="dot", width=1.8),
        )
    )

fig.add_trace(
    go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["actual"],
        mode="lines+markers",
        name="Факт (тест)",
        line=dict(color="#111111", width=2.4),
        marker=dict(size=5),
    )
)
fig.add_trace(
    go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["pred_baseline_shift7"],
        mode="lines",
        name=f"Baseline shift(7) (MAE: {mae_baseline:,.0f})",
        line=dict(color="#d62728", dash="dash", width=1.8),
    )
)
fig.add_trace(
    go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["pred_rolling_7"],
        mode="lines",
        name=f"Rolling 7д (MAE: {mae_rolling7:,.0f})",
        line=dict(color="#1f77b4", width=2.2),
    )
)
fig.add_trace(
    go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["pred_rolling_14"],
        mode="lines",
        name=f"Rolling 14д (MAE: {mae_rolling14:,.0f})",
        line=dict(color="#2ca02c", width=2.2),
    )
)
fig.update_layout(
    title="Сравнение однодневных прогнозов и фактической выручки (paid)",
    xaxis_title="Дата",
    yaxis_title="Выручка",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("Закономерности по дням недели и месяцам")

df_season = daily.to_frame("revenue")
df_season["weekday_num"] = df_season.index.dayofweek
df_season["weekday"] = df_season["weekday_num"].map(WEEKDAY_RU)
df_season["month_num"] = df_season.index.month
df_season["month"] = df_season["month_num"].map(MONTH_RU)

by_weekday = (
    df_season.groupby(["weekday_num", "weekday"], as_index=False)["revenue"]
    .agg(days="count", mean_revenue="mean", total_revenue="sum")
    .sort_values("weekday_num")
)
by_month = (
    df_season.groupby(["month_num", "month"], as_index=False)["revenue"]
    .agg(days="count", mean_revenue="mean", total_revenue="sum")
    .sort_values("month_num")
)

col_w, col_m = st.columns(2)
with col_w:
    fig_w = px.bar(
        by_weekday,
        x="weekday",
        y="mean_revenue",
        text=by_weekday["mean_revenue"].map(lambda v: f"{v / 1e6:.2f}M"),
        title="Средняя дневная выручка по дням недели",
        labels={"weekday": "День недели", "mean_revenue": "Средняя выручка в день"},
    )
    fig_w.add_hline(y=float(daily.mean()), line_dash="dash", line_color="red", annotation_text="Общее среднее")
    st.plotly_chart(fig_w, width="stretch")

with col_m:
    fig_m = px.bar(
        by_month,
        x="month",
        y="mean_revenue",
        text=by_month.apply(lambda r: f"{r['mean_revenue'] / 1e6:.2f}M ({int(r['days'])}д)", axis=1),
        title="Средняя дневная выручка по месяцам (2025)",
        labels={"month": "Месяц", "mean_revenue": "Средняя выручка в день"},
    )
    fig_m.add_hline(y=float(daily.mean()), line_dash="dash", line_color="red", annotation_text="Общее среднее")
    st.plotly_chart(fig_m, width="stretch")

st.info(
    "**Наблюдаемые закономерности:**\n"
    "- **По дням недели:** средняя дневная выручка почти не меняется (от `21.43 млн` в четверг до `22.22 млн` в воскресенье, разброс ~`3.7%`), "
    "поэтому выраженного «эффекта выходных» нет; более высокая суммарная выручка среды (`1,144.8 млн`) объясняется тем, что в 2025 году 53 среды и по 52 остальных дня.\n"
    "- **По месяцам:** суммарная выручка выше в 31-дневных месяцах (декабрь `697.3 млн`, январь `690.1 млн`) и ниже в коротких (февраль `632.6 млн`, сентябрь `633.4 млн`), "
    "однако по среднедневной выручке февраль даже лидирует (`22.59 млн/день`). Сезонности нет — колебания вызваны числом дней в месяце и случайным шумом синтетического генератора."
)

st.divider()
st.subheader("Таблица «дата — факт — прогнозы — ошибки» (30 тестовых дней)")
display_df = forecast_df.copy()
display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
st.dataframe(display_df, width="stretch", hide_index=True)

st.download_button(
    "Скачать таблицу прогнозов (forecast_comparison.csv)",
    FORECAST_CSV_PATH.read_bytes(),
    file_name="forecast_comparison.csv",
    mime="text/csv",
)
