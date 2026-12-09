"""
Задача 07: Кофейни (WAPE, результат Datanto: 37.19)
===================================================

Главная идея (очистка «грязных» данных + иерархическая декомпозиция выручки):
  Выгрузка заказов за 20 авг – 30 сен содержит пропуски и аномалии.
  Сначала аккуратно очищаем данные:
    1. Удаляем дубликаты в `orders.csv`.
    2. Восстанавливаем пропущенный `shop_id` по уникальному `terminal_id` из `shops.csv`.
    3. Приводим `status` к нижнему регистру и убираем пробелы (`paid`).
    4. Восстанавливаем пропущенные `unit_price` медианой по `(city, sku)`
       (по условию цена товара одинакова во всех кофейнях одного города).
    5. Учитываем дату открытия `opened_at`: до открытия кофейни выручка = 0!

  Затем прогнозируем дневную выручку через физически понятную декомпозицию:
    Выручка(shop, day) = Трафик(заказов/день) * Коэф_выходного * Доля_paid * Средний_чек - Поправка_медианы

  Ключевой приём для новых/малоопытных кофеен — иерархическое сглаживание (Empirical Bayes):
    - Базовый трафик кофейни сглаживается к априору `Ridge(seats)` + смещение города.
    - Доля оплаченных заказов (`paid`) и средний чек сглаживаются к средним по городу/сети.
    - Поправка на асимметрию `E[X^3] / (6 * E[X^2])` переводит прогноз из среднего
      в медиану составного пуассоновского распределения, что напрямую снижает WAPE (L1).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"


def load_and_clean_data():
    """Загружает и очищает заказы, позиции и справочник кофеен."""
    orders = pd.read_csv(DATA_DIR / "orders.csv").drop_duplicates().copy()
    items = pd.read_csv(DATA_DIR / "order_items.csv")
    shops = pd.read_csv(DATA_DIR / "shops.csv").set_index("shop_id")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # 1. Восстанавливаем пропуски shop_id по terminal_id
    terminal_to_shop = shops.reset_index().set_index("terminal_id")["shop_id"]
    orders["shop_id"] = orders["shop_id"].fillna(orders["terminal_id"].map(terminal_to_shop))
    orders["date"] = pd.to_datetime(orders["created_at"]).dt.normalize()
    orders["is_paid"] = orders["status"].str.strip().str.lower().eq("paid")

    # Сводка всех заказов по дням (нужна для оценки трафика и доли оплаченных)
    totals = orders.groupby(["shop_id", "date"]).agg(n_orders=("is_paid", "size"), n_paid=("is_paid", "sum"))

    # 2. Позиции только оплаченных заказов + восстановление цены по (city, sku)
    paid_orders = orders[orders["is_paid"]][["order_id", "shop_id", "date"]]
    rows = items.merge(paid_orders, on="order_id", validate="many_to_one")
    rows["city"] = rows["shop_id"].map(shops["city"])

    # Таблица тестовых ключей вида SH01_2026-10-01
    test = sample["key"].str.split("_", expand=True).set_axis(["shop_id", "date"], axis=1)
    test["date"] = pd.to_datetime(test["date"])

    return shops, rows, totals, sample, test


def annotate_calendar(df: pd.DataFrame, shops: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки открытости кофейни, выходного дня, города и числа мест."""
    out = df.copy()
    out["open"] = out["date"] >= pd.to_datetime(out["shop_id"].map(shops["opened_at"]))
    out["weekend"] = out["date"].dt.day_of_week >= 5
    out["city"] = out["shop_id"].map(shops["city"])
    out["seats"] = out["shop_id"].map(shops["seats"])
    return out


def build_daily_table(rows_subset: pd.DataFrame, shops: pd.DataFrame) -> pd.DataFrame:
    """Агрегирует дневную выручку по всем (shop_id, date) в диапазоне дат."""
    r = rows_subset.copy()
    city_sku_price = r.groupby(["city", "sku"])["unit_price"].transform("median")
    r["sales"] = r["qty"] * r["unit_price"].fillna(city_sku_price)
    rev = r.groupby(["shop_id", "date"])["sales"].sum()

    idx = pd.MultiIndex.from_product(
        [shops.index, pd.date_range(r["date"].min(), r["date"].max())],
        names=["shop_id", "date"],
    )
    daily = rev.reindex(idx, fill_value=0.0).rename("revenue").reset_index()
    return annotate_calendar(daily, shops)


def fit_hierarchical_model(
    daily_tr: pd.DataFrame,
    rows_tr: pd.DataFrame,
    totals: pd.DataFrame,
    shops: pd.DataFrame,
    shrink_days: float = 1.5,
    ticket_pool: float = 10000.0,
    pay_pool: float = 10000.0,
) -> dict[str, list[float]]:
    """
    Оценивает прогноз выручки для каждой кофейни на 7 дней недели
    с иерархическим сглаживанием трафика, доли оплат и среднего чека.
    """
    df = daily_tr[daily_tr["open"]].merge(totals, on=["shop_id", "date"], validate="one_to_one")

    # 1. Итеративная оценка коэффициента выходных `mult` (чтобы новые открытия не искажали календарь)
    mult = 1.25
    for _ in range(3):
        exposure = pd.Series(np.where(df["weekend"], mult, 1.0), index=df.index)
        raw_rate = df.groupby("shop_id")["n_orders"].sum() / exposure.groupby(df["shop_id"]).sum()
        effects = (df["n_orders"] / df["shop_id"].map(raw_rate)).groupby(df["weekend"]).mean()
        mult = float(effects[True] / effects[False])

    # 2. Базовый трафик кофейни + сглаживание к априору по числу мест и городу
    weekend_w = np.where(df["weekend"], mult, 1.0)
    days_eff = pd.Series(weekend_w, index=df.index).groupby(df["shop_id"]).sum()
    hist_flow = df.groupby("shop_id")["n_orders"].sum() / days_eff

    known = shops.join(hist_flow.rename("traffic")).dropna(subset=["traffic"])
    reg = Ridge(alpha=1.0).fit(
        known[["seats"]],
        known["traffic"],
        sample_weight=days_eff.loc[known.index] / (days_eff.loc[known.index] + 3.0),
    )
    prior_flow = pd.Series(reg.predict(shops[["seats"]]), index=shops.index)
    city_offset = (known["traffic"] - prior_flow.loc[known.index]).groupby(known["city"]).mean()
    prior_flow = prior_flow + 0.35 * shops["city"].map(city_offset).fillna(0.0)

    flow = ((hist_flow * days_eff + shrink_days * prior_flow) / (days_eff + shrink_days)).fillna(prior_flow)

    # 3. Средний чек (сглажен к среднему по городу) и доля оплаченных заказов (сглажена к сети)
    past = rows_tr[rows_tr["shop_id"].isin(df["shop_id"].unique())].copy()
    med_price = past.groupby(["city", "sku"])["unit_price"].transform("median")
    past["sales"] = past["qty"] * past["unit_price"].fillna(med_price)

    tickets = past.groupby(["shop_id", "order_id"])["sales"].sum().reset_index()
    tickets["city"] = tickets["shop_id"].map(shops["city"])

    counts = df.groupby("shop_id")[["n_paid", "n_orders"]].sum()
    city_ticket = shops["city"].map(tickets.groupby("city")["sales"].mean())
    shop_ticket = (
        (tickets.groupby("shop_id")["sales"].sum() + ticket_pool * city_ticket)
        / (counts["n_paid"] + ticket_pool)
    ).fillna(city_ticket)

    global_paid_rate = counts["n_paid"].sum() / counts["n_orders"].sum()
    shop_paid_rate = (
        (counts["n_paid"] + pay_pool * global_paid_rate) / (counts["n_orders"] + pay_pool)
    ).reindex(shops.index).fillna(global_paid_rate)

    # 4. Поправка «среднее -> медиана» для составного пуассоновского распределения (снижает WAPE)
    third = tickets["sales"].pow(3).groupby(tickets["city"]).mean()
    second = tickets["sales"].pow(2).groupby(tickets["city"]).mean()
    median_shift = shops["city"].map(third / (6.0 * second))

    # Итоговый прогноз по 7 дням недели для каждой кофейни
    model = {}
    for shop_id in shops.index:
        week_preds = []
        for dow in range(7):
            day_mult = mult if dow >= 5 else 1.0
            expected_rev = flow[shop_id] * day_mult * shop_paid_rate[shop_id] * shop_ticket[shop_id]
            week_preds.append(max(0.0, float(expected_rev - median_shift[shop_id])))
        model[shop_id] = week_preds
    return model


def predict_revenue(model: dict[str, list[float]], frame: pd.DataFrame) -> np.ndarray:
    """Возвращает прогноз выручки (0 для закрытых кофеен)."""
    return np.array([
        model[shop_id][date.weekday()] if is_open else 0.0
        for shop_id, date, is_open in zip(frame["shop_id"], frame["date"], frame["open"])
    ])


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.abs(y_true - y_pred).sum() / np.sum(y_true))


def main():
    parser = argparse.ArgumentParser(description="Задача 07: Кофейни")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    shops, rows, totals, sample, test = load_and_clean_data()

    # Временная валидация на 4 окнах (включая 31-дневное окно, аналогичное октябрю)
    windows = [("2026-09-02", 14), ("2026-09-09", 14), ("2026-09-16", 14), ("2026-08-30", 31)]
    for cutoff_str, horizon in windows:
        cutoff = pd.Timestamp(cutoff_str)
        rows_tr = rows[rows["date"] <= cutoff]
        rows_va = rows[(rows["date"] > cutoff) & (rows["date"] <= cutoff + pd.Timedelta(days=horizon))]
        daily_tr = build_daily_table(rows_tr, shops)
        daily_va = build_daily_table(rows_va, shops)
        model = fit_hierarchical_model(daily_tr, rows_tr, totals, shops)
        preds = predict_revenue(model, daily_va)
        print(f"Окно > {cutoff_str} ({horizon:2d} дн.) | WAPE: {wape(daily_va['revenue'].to_numpy(), preds):.5f}")

    # Финальное обучение на всех данных и прогноз на октябрь
    daily_all = build_daily_table(rows, shops)
    model = fit_hierarchical_model(daily_all, rows, totals, shops)
    test_annotated = annotate_calendar(test, shops)
    preds = np.round(predict_revenue(model, test_annotated), 2)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"key": sample["key"], "revenue": preds}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(preds)} строк)")


if __name__ == "__main__":
    main()
