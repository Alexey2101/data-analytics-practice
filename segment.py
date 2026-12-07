from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Индивидуальное условие: порог «зоны риска» выбран 90 дней (сравнение с 60 и 120 днями ниже)
RISK_DAYS = 90
NEW_DAYS = 30
LOYAL_MIN_ORDERS = 3
RISK_MIN_ORDERS = 2


def assign_segment(rfm_df: pd.DataFrame, risk_days: int = RISK_DAYS) -> pd.Series:
    """Назначает каждому клиенту ровно один сегмент с учётом заданного приоритета правил."""
    cond_risk = (rfm_df["recency"] > risk_days) & (rfm_df["frequency"] >= RISK_MIN_ORDERS)
    cond_loyal = rfm_df["frequency"] >= LOYAL_MIN_ORDERS
    cond_new = rfm_df["first_days"] <= NEW_DAYS

    return pd.Series(
        np.select(
            [cond_risk, cond_loyal, cond_new],
            ["В зоне риска", "Постоянный", "Новый"],
            default="Прочий",
        ),
        index=rfm_df.index,
        dtype="string",
    )


def main() -> None:
    s = pd.read_csv("data/clean/sales.csv", parse_dates=["date"])
    s = s.loc[s["status"].eq("paid")].copy()
    s["revenue"] = s["price"] * s["quantity"]

    # Проверка согласованности customer_id внутри order_id (обеспечена на дне 6)
    assert s.groupby("order_id")["customer_id"].nunique().max() == 1, (
        "Нарушена согласованность customer_id внутри order_id!"
    )

    orders = s.groupby(["customer_id", "order_id"], as_index=False).agg(
        date=("date", "max"),
        amount=("revenue", "sum"),
    )

    as_of = orders["date"].max() + pd.Timedelta(days=1)

    rfm = orders.groupby("customer_id").agg(
        first=("date", "min"),
        last=("date", "max"),
        frequency=("order_id", "nunique"),
        monetary=("amount", "sum"),
    )
    rfm["recency"] = (as_of - rfm["last"]).dt.days
    rfm["first_days"] = (as_of - rfm["first"]).dt.days
    rfm = rfm.drop(columns=["first", "last"])

    print("=== RFM describe ===")
    print(rfm[["frequency", "monetary", "recency", "first_days"]].describe())

    # Назначаем каждому клиенту ровно один сегмент по приоритету
    rfm["segment"] = assign_segment(rfm, risk_days=RISK_DAYS)

    # Проверки целостности
    assert rfm.index.is_unique, "Нарушена уникальность клиентов!"
    assert int(rfm["monetary"].sum()) == int(orders["amount"].sum()), (
        "Сумма Monetary не совпадает с выручкой оплаченных заказов!"
    )

    # Таблица правил сегментации
    rules_df = pd.DataFrame([
        {
            "priority": 1,
            "segment": "В зоне риска",
            "rule": f"recency > {RISK_DAYS} дней и frequency >= {RISK_MIN_ORDERS}",
            "description": "Ранее возвращавшиеся клиенты, не покупавшие дольше порога оттока",
        },
        {
            "priority": 2,
            "segment": "Постоянный",
            "rule": f"frequency >= {LOYAL_MIN_ORDERS} (и recency <= {RISK_DAYS} дней)",
            "description": "Активные лояльные клиенты с 3 и более оплаченными заказами",
        },
        {
            "priority": 3,
            "segment": "Новый",
            "rule": f"первая покупка <= {NEW_DAYS} дней назад (frequency < {LOYAL_MIN_ORDERS})",
            "description": "Недавно привлечённые клиенты в первые 30 дней после старта",
        },
        {
            "priority": 4,
            "segment": "Прочий",
            "rule": "Все остальные клиенты",
            "description": "Разовые или редкие покупатели без перехода в постоянные и без риска оттока",
        },
    ])
    print("\n=== Таблица правил сегментации (по приоритету) ===")
    print(rules_df.to_string(index=False))

    # Сводка по сегментам: клиенты, заказы, выручка, средний чек, доля выручки
    total_revenue = rfm["monetary"].sum()
    summary = (
        rfm.groupby("segment", as_index=False)
        .agg(
            customers=("monetary", "size"),
            orders=("frequency", "sum"),
            revenue=("monetary", "sum"),
            avg_customer_monetary=("monetary", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )
    summary["avg_check"] = summary["revenue"] / summary["orders"]
    summary["customer_share_pct"] = (summary["customers"] / len(rfm) * 100).round(2)
    summary["revenue_share_pct"] = (summary["revenue"] / total_revenue * 100).round(2)

    assert abs(summary["revenue_share_pct"].sum() - 100.0) <= 0.05, (
        "Сумма долей выручки не сходится к 100%!"
    )

    print("\n=== Сводка по сегментам ===")
    print(summary.to_string(index=False))
    print(
        f"Проверка суммы Monetary: {int(rfm['monetary'].sum()):,} == {int(orders['amount'].sum()):,} | "
        f"Сумма долей выручки: {summary['revenue_share_pct'].sum():.2f}% | "
        f"Уникальных клиентов: {len(rfm):,}"
    )

    # Сравнение порогов «зоны риска» (60 vs 90 vs 120 дней)
    cmp_rows = []
    for thr in [60, 90, 120]:
        seg_tmp = assign_segment(rfm, risk_days=thr)
        vc = seg_tmp.value_counts()
        rev_by = rfm.groupby(seg_tmp)["monetary"].sum()
        cmp_rows.append({
            "risk_days": thr,
            "risk_customers": int(vc.get("В зоне риска", 0)),
            "risk_share_pct": round(vc.get("В зоне риска", 0) / len(rfm) * 100, 2),
            "risk_revenue_pct": round(rev_by.get("В зоне риска", 0) / total_revenue * 100, 2),
            "loyal_customers": int(vc.get("Постоянный", 0)),
            "new_customers": int(vc.get("Новый", 0)),
            "other_customers": int(vc.get("Прочий", 0)),
        })
    cmp_df = pd.DataFrame(cmp_rows)
    print("\n=== Сравнение порогов «зоны риска» (60 / 90 / 120 дней) ===")
    print(cmp_df.to_string(index=False))

    # Сохранение результатов в data/clean/
    out_dir = Path("data/clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    rfm.reset_index().to_csv(out_dir / "customer_segments.csv", index=False)
    summary.to_csv(out_dir / "segment_summary.csv", index=False)
    rules_df.to_csv(out_dir / "segment_rules.csv", index=False)

    # Графики в charts/
    charts_dir = Path("charts")
    charts_dir.mkdir(exist_ok=True)

    # 1. Диаграмма сегментов (число клиентов и выручка)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(summary["segment"], summary["customers"])
    axes[0].set_title("Количество клиентов по сегментам")
    axes[0].set_ylabel("Клиенты, чел.")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(summary["segment"], summary["revenue"] / 1e9)
    axes[1].set_title("Выручка по сегментам")
    axes[1].set_ylabel("Выручка, млрд")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(charts_dir / "segments_bar.png", dpi=150)
    plt.close()

    # 2. График Recency–Monetary
    palette = {
        "Постоянный": "#2ca02c",
        "В зоне риска": "#d62728",
        "Новый": "#1f77b4",
        "Прочий": "#7f7f7f",
    }
    plt.figure(figsize=(10, 5.5))
    for seg_name, color in palette.items():
        part = rfm[rfm["segment"] == seg_name]
        plt.scatter(
            part["recency"],
            part["monetary"] / 1e6,
            s=10,
            alpha=0.35,
            color=color,
            label=f"{seg_name} ({len(part):,})",
        )
    plt.axvline(RISK_DAYS, color="black", linestyle="--", linewidth=1.2, label=f"Порог риска: {RISK_DAYS} дн.")
    plt.title("Распределение клиентов: Recency — Monetary по сегментам")
    plt.xlabel("Recency (дней с последней покупки)")
    plt.ylabel("Monetary (суммарная выручка, млн)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(charts_dir / "recency_monetary.png", dpi=150)
    plt.close()

    print("\nФайлы сегментации и графики успешно сохранены.")


if __name__ == "__main__":
    main()
