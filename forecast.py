import json
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Seed дня 6 (единый для generate_sales.py и corrupt_sales.py)
SEED = 42
TEST_DAYS = 30
CLEAN_SALES_PATH = Path("data/clean/sales.csv")
FORECAST_CSV_PATH = Path("data/clean/forecast_comparison.csv")
FORECAST_SUMMARY_PATH = Path("data/clean/forecast_summary.json")
CHARTS_DIR = Path("charts")

WEEKDAY_RU = {
    0: "Пн",
    1: "Вт",
    2: "Ср",
    3: "Чт",
    4: "Пт",
    5: "Сб",
    6: "Вс",
}

MONTH_RU = {
    1: "Янв",
    2: "Фев",
    3: "Мар",
    4: "Апр",
    5: "Май",
    6: "Июн",
    7: "Июл",
    8: "Авг",
    9: "Сен",
    10: "Окт",
    11: "Ноя",
    12: "Дек",
}


def load_daily_revenue(sales_path: Path = CLEAN_SALES_PATH) -> pd.Series:
    """Загружает очищенные продажи (paid) и агрегирует ежедневную выручку без пропусков дат."""
    s = pd.read_csv(sales_path, parse_dates=["date"])
    s = s.loc[s["status"].eq("paid")].copy()
    s["revenue"] = s["price"] * s["quantity"]
    daily = s.groupby(s["date"].dt.normalize())["revenue"].sum().asfreq("D", fill_value=0)
    daily.name = "revenue"
    return daily


def build_forecast_table(daily: pd.Series, test_days: int = TEST_DAYS) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Строит 1-дневные скользящие прогнозы на последних test_days днях без утечки будущего."""
    train, test = daily.iloc[:-test_days], daily.iloc[-test_days:]

    # Сценарий: однодневный прогноз с ежедневным обновлением фактических наблюдений.
    # Для прогноза дня t используются только данные строго до дня t (shift(7) и shift(1).rolling(w)).
    pred_baseline = daily.shift(7).reindex(test.index)
    pred_rolling7 = daily.shift(1).rolling(7).mean().reindex(test.index)
    pred_rolling14 = daily.shift(1).rolling(14).mean().reindex(test.index)

    df = pd.DataFrame(
        {
            "date": test.index.strftime("%Y-%m-%d"),
            "actual": test.values.astype(float),
            "pred_baseline_shift7": pred_baseline.values.astype(float),
            "pred_rolling_7": pred_rolling7.values.astype(float),
            "pred_rolling_14": pred_rolling14.values.astype(float),
        }
    )

    df["error_baseline_shift7"] = df["actual"] - df["pred_baseline_shift7"]
    df["abs_error_baseline_shift7"] = df["error_baseline_shift7"].abs()

    df["error_rolling_7"] = df["actual"] - df["pred_rolling_7"]
    df["abs_error_rolling_7"] = df["error_rolling_7"].abs()

    df["error_rolling_14"] = df["actual"] - df["pred_rolling_14"]
    df["abs_error_rolling_14"] = df["error_rolling_14"].abs()

    # Проверки качества тестового периода
    assert len(df) == test_days, f"Ожидалась длина теста {test_days}, получено {len(df)}"
    pred_cols = ["pred_baseline_shift7", "pred_rolling_7", "pred_rolling_14"]
    assert not df[["actual", *pred_cols]].isna().any().any(), "Обнаружены NaN в факте или прогнозах!"

    return train, test, df


def compute_seasonality_tables(daily: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Считает статистику выручки по дням недели и месяцам."""
    df = daily.to_frame("revenue")
    df["weekday_num"] = df.index.dayofweek
    df["weekday"] = df["weekday_num"].map(WEEKDAY_RU)
    df["month_num"] = df.index.month
    df["month"] = df["month_num"].map(MONTH_RU)

    by_weekday = (
        df.groupby(["weekday_num", "weekday"], as_index=False)["revenue"]
        .agg(days="count", mean_revenue="mean", median_revenue="median", std_revenue="std", total_revenue="sum")
        .sort_values("weekday_num")
    )
    by_month = (
        df.groupby(["month_num", "month"], as_index=False)["revenue"]
        .agg(days="count", mean_revenue="mean", median_revenue="median", std_revenue="std", total_revenue="sum")
        .sort_values("month_num")
    )
    return by_weekday, by_month


def save_forecast_chart(
    daily: pd.Series,
    comparison_df: pd.DataFrame,
    mae_scores: dict[str, float],
    output_path: Path,
) -> None:
    """Сохраняет график факта и однодневных прогнозов на тестовом участке."""
    test_dates = pd.to_datetime(comparison_df["date"])
    context_train = daily.iloc[-(TEST_DAYS + 14) : -TEST_DAYS]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax = axes[0]
    ax.plot(
        context_train.index,
        context_train.values / 1e6,
        color="#9e9e9e",
        linestyle=":",
        linewidth=1.5,
        label="Train (последние 14 дней)",
    )
    ax.plot(
        test_dates,
        comparison_df["actual"] / 1e6,
        color="#111111",
        marker="o",
        markersize=4,
        linewidth=2.0,
        label="Факт (тест, 30 дней)",
    )
    ax.plot(
        test_dates,
        comparison_df["pred_baseline_shift7"] / 1e6,
        color="#d62728",
        linestyle="--",
        linewidth=1.6,
        label=f"Baseline shift(7) — MAE: {mae_scores['baseline_shift7']:,.0f}",
    )
    ax.plot(
        test_dates,
        comparison_df["pred_rolling_7"] / 1e6,
        color="#1f77b4",
        linewidth=2.0,
        label=f"Rolling 7д shift(1) — MAE: {mae_scores['rolling_7']:,.0f}",
    )
    ax.plot(
        test_dates,
        comparison_df["pred_rolling_14"] / 1e6,
        color="#2ca02c",
        linewidth=2.0,
        label=f"Rolling 14д shift(1) — MAE: {mae_scores['rolling_14']:,.0f}",
    )
    ax.axvline(test_dates.iloc[0], color="#444444", linestyle="-.", linewidth=1.1, label="Начало теста (30 дней)")
    ax.set_title("Однодневный скользящий прогноз выручки (1-day-ahead): факт и модели на тесте")
    ax.set_ylabel("Выручка, млн")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax_err = axes[1]
    ax_err.plot(
        test_dates,
        comparison_df["abs_error_baseline_shift7"] / 1e6,
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label="|Ошибка| Baseline shift(7)",
    )
    ax_err.plot(
        test_dates,
        comparison_df["abs_error_rolling_7"] / 1e6,
        color="#1f77b4",
        linewidth=1.5,
        label="|Ошибка| Rolling 7д",
    )
    ax_err.plot(
        test_dates,
        comparison_df["abs_error_rolling_14"] / 1e6,
        color="#2ca02c",
        linewidth=1.5,
        label="|Ошибка| Rolling 14д",
    )
    ax_err.set_title("Абсолютные ошибки прогнозов по дням теста")
    ax_err.set_xlabel("Дата")
    ax_err.set_ylabel("|Ошибка|, млн")
    ax_err.grid(alpha=0.25)
    ax_err.legend(loc="upper right", ncol=3, fontsize=8.5)
    ax_err.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_seasonality_chart(
    daily: pd.Series,
    by_weekday: pd.DataFrame,
    by_month: pd.DataFrame,
    output_path: Path,
) -> None:
    """Сохраняет сравнение средней дневной выручки по дням недели и по месяцам."""
    overall_mean = float(daily.mean())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Дни недели
    w_bars = axes[0].bar(by_weekday["weekday"], by_weekday["mean_revenue"] / 1e6, color="#4c78a8")
    axes[0].axhline(overall_mean / 1e6, color="#d62728", linestyle="--", linewidth=1.2, label=f"Среднее: {overall_mean / 1e6:.2f} млн")
    axes[0].set_title("Средняя дневная выручка по дням недели")
    axes[0].set_ylabel("Средняя выручка в день, млн")
    axes[0].set_ylim(0, max(by_weekday["mean_revenue"] / 1e6) * 1.18)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right")
    for bar in w_bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Месяцы (среднедневная выручка + подпись числа дней)
    m_bars = axes[1].bar(by_month["month"], by_month["mean_revenue"] / 1e6, color="#54a24b")
    axes[1].axhline(overall_mean / 1e6, color="#d62728", linestyle="--", linewidth=1.2, label=f"Среднее: {overall_mean / 1e6:.2f} млн")
    axes[1].set_title("Средняя дневная выручка по месяцам (2025)")
    axes[1].set_ylabel("Средняя выручка в день, млн")
    axes[1].set_ylim(0, max(by_month["mean_revenue"] / 1e6) * 1.18)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="lower right")
    for bar, days in zip(m_bars, by_month["days"]):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}\n({days}д)", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    daily = load_daily_revenue()
    train, test, comparison_df = build_forecast_table(daily, test_days=TEST_DAYS)

    mae_baseline = float(np.mean(np.abs(comparison_df["actual"] - comparison_df["pred_baseline_shift7"])))
    mae_rolling7 = float(np.mean(np.abs(comparison_df["actual"] - comparison_df["pred_rolling_7"])))
    mae_rolling14 = float(np.mean(np.abs(comparison_df["actual"] - comparison_df["pred_rolling_14"])))

    mae_scores = {
        "baseline_shift7": mae_baseline,
        "rolling_7": mae_rolling7,
        "rolling_14": mae_rolling14,
    }

    # Сохранение таблицы "дата — факт — прогнозы — ошибки"
    FORECAST_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(FORECAST_CSV_PATH, index=False)

    # Проверка воспроизводимости MAE по сохранённому CSV
    reloaded = pd.read_csv(FORECAST_CSV_PATH)
    assert len(reloaded) == TEST_DAYS
    assert not reloaded[["pred_baseline_shift7", "pred_rolling_7", "pred_rolling_14"]].isna().any().any()
    assert abs(float(np.mean(np.abs(reloaded["actual"] - reloaded["pred_baseline_shift7"]))) - mae_baseline) < 1e-6
    assert abs(float(np.mean(np.abs(reloaded["actual"] - reloaded["pred_rolling_7"]))) - mae_rolling7) < 1e-6
    assert abs(float(np.mean(np.abs(reloaded["actual"] - reloaded["pred_rolling_14"]))) - mae_rolling14) < 1e-6
    assert abs(float(reloaded["abs_error_baseline_shift7"].mean()) - mae_baseline) < 1e-6
    assert abs(float(reloaded["abs_error_rolling_7"].mean()) - mae_rolling7) < 1e-6
    assert abs(float(reloaded["abs_error_rolling_14"].mean()) - mae_rolling14) < 1e-6

    # Прогноз следующего дня (1-day-ahead после последнего наблюдённого дня)
    last_observed_date = daily.index.max()
    next_day = last_observed_date + pd.Timedelta(days=1)
    next_pred_baseline = float(daily.iloc[-7])
    next_pred_rolling7 = float(daily.iloc[-7:].mean())
    next_pred_rolling14 = float(daily.iloc[-14:].mean())

    model_labels = {
        "baseline_shift7": "Базовая модель (shift(7), тот же день недели 7 дней назад)",
        "rolling_7": "Скользящее среднее 7 дней (shift(1).rolling(7).mean())",
        "rolling_14": "Скользящее среднее 14 дней (shift(1).rolling(14).mean())",
    }
    next_day_preds = {
        "baseline_shift7": next_pred_baseline,
        "rolling_7": next_pred_rolling7,
        "rolling_14": next_pred_rolling14,
    }

    best_two_key = min(["baseline_shift7", "rolling_7"], key=lambda k: mae_scores[k])
    best_all_key = min(["baseline_shift7", "rolling_7", "rolling_14"], key=lambda k: mae_scores[k])

    # Анализ дней недели и месяцев
    by_weekday, by_month = compute_seasonality_tables(daily)

    # Графики
    CHARTS_DIR.mkdir(exist_ok=True)
    save_forecast_chart(daily, comparison_df, mae_scores, CHARTS_DIR / "forecast_comparison.png")
    save_seasonality_chart(daily, by_weekday, by_month, CHARTS_DIR / "seasonality_weekday_month.png")

    # Сводный JSON для удобного отображения в Streamlit и проверки
    summary_payload = {
        "seed": SEED,
        "scenario": "1-day-ahead rolling forecast (ежедневное обновление фактическими данными, без многошагового прогноза всего месяца из одной точки)",
        "daily_points": int(len(daily)),
        "train_start": train.index.min().strftime("%Y-%m-%d"),
        "train_end": train.index.max().strftime("%Y-%m-%d"),
        "train_days": int(len(train)),
        "test_start": test.index.min().strftime("%Y-%m-%d"),
        "test_end": test.index.max().strftime("%Y-%m-%d"),
        "test_days": int(len(test)),
        "mae": {k: round(v, 2) for k, v in mae_scores.items()},
        "improvement_rolling7_vs_baseline_pct": round((mae_baseline - mae_rolling7) / mae_baseline * 100, 2),
        "improvement_rolling14_vs_rolling7_pct": round((mae_rolling7 - mae_rolling14) / mae_rolling7 * 100, 2),
        "improvement_rolling14_vs_baseline_pct": round((mae_baseline - mae_rolling14) / mae_baseline * 100, 2),
        "next_day": next_day.strftime("%Y-%m-%d"),
        "next_day_predictions": {k: round(v, 2) for k, v in next_day_preds.items()},
        "selected_model_two": best_two_key,
        "selected_model_all": best_all_key,
        "synthetic_warning": (
            f"Данные синтетические (SEED={SEED}, равномерное распределение дат по 2025 году): "
            "выраженная недельная и месячная сезонность отсутствует, поэтому сглаживание шума скользящим средним "
            "превосходит сезонный сдвиг на 7 дней, а прогноз отражает лишь средний уровень синтетического генератора."
        ),
    }
    with open(FORECAST_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    # Печать результатов
    print("=== Сценарий прогнозирования ===")
    print(f"Seed генератора данных (день 6): {SEED}")
    print("Выбранный сценарий: однодневный скользящий прогноз (1-day-ahead rolling forecast) с ежедневным обновлением.")
    print(f"Период ряда: {daily.index.min().date()} .. {daily.index.max().date()} ({len(daily)} дн., нулевых дней: {int((daily == 0).sum())})")
    print(f"Train: {train.index.min().date()} .. {train.index.max().date()} ({len(train)} дн.) | Test: {test.index.min().date()} .. {test.index.max().date()} ({len(test)} дн.)")

    print("\n=== Сравнение моделей по MAE на последних 30 днях ===")
    print(f"MAE базовой модели (shift(7)):        {mae_baseline:,.2f}")
    print(f"MAE скользящего среднего 7 дней:      {mae_rolling7:,.2f} (снижение на {summary_payload['improvement_rolling7_vs_baseline_pct']:.2f}% к baseline)")
    print(f"MAE скользящего среднего 14 дней:     {mae_rolling14:,.2f} (снижение на {summary_payload['improvement_rolling14_vs_rolling7_pct']:.2f}% к 7д, {summary_payload['improvement_rolling14_vs_baseline_pct']:.2f}% к baseline)")

    print(f"\n=== Прогноз на один следующий день ({next_day.date()}) ===")
    print(f"  - Baseline shift(7) (день {daily.index[-7].date()}): {next_pred_baseline:,.2f}")
    print(f"  - Rolling 7 дней (среднее за {daily.index[-7].date()}..{daily.index[-1].date()}): {next_pred_rolling7:,.2f}")
    print(f"  - Rolling 14 дней (среднее за {daily.index[-14].date()}..{daily.index[-1].date()}): {next_pred_rolling14:,.2f}")
    print(f"Выбор из двух базовых вариантов (shift(7) vs rolling(7)): {model_labels[best_two_key]} -> {next_day_preds[best_two_key]:,.2f}")
    print(f"Выбор с учётом индивидуального условия (окно 7 vs 14 дней): {model_labels[best_all_key]} -> {next_day_preds[best_all_key]:,.2f}")

    print("\n=== Выручка по дням недели ===")
    print(by_weekday.to_string(index=False))

    print("\n=== Выручка по месяцам ===")
    print(by_month.to_string(index=False))

    print(f"\nТаблица прогнозов сохранена: {FORECAST_CSV_PATH}")
    print(f"Сводка сохранена: {FORECAST_SUMMARY_PATH}")
    print(f"Графики сохранены: {CHARTS_DIR / 'forecast_comparison.png'}, {CHARTS_DIR / 'seasonality_weekday_month.png'}")


if __name__ == "__main__":
    main()
