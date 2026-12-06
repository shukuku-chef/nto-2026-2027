"""Quantify separately how much day-level traffic and basket information matter."""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work/B/7"))
from forecast import daily, rows, totals, wape
from stress import fixed_pair


def audit(cutoff, horizon):
    end = pd.Timestamp(cutoff)
    horizon_end = end + pd.Timedelta(days=horizon)
    past = daily(rows[rows.date <= end])
    panel = daily(rows[rows.date <= horizon_end])
    future = panel[panel.date > end].copy()
    _, estimate = fixed_pair(past, future, end)
    future["estimate"] = estimate
    valid = future.loc[future.open].merge(totals, on=["shop_id", "date"], validate="one_to_one")
    history = past.loc[past.open].merge(totals, on=["shop_id", "date"], validate="one_to_one")
    grouped = history.groupby("city")[["revenue", "paid", "n"]].sum()
    expected_basket = valid.city.map(grouped.revenue / grouped.paid)
    expected_purchased_total = valid.city.map(grouped.revenue / grouped.n)
    expected_basket = expected_basket.fillna(history.revenue.sum() / history.paid.sum())
    expected_purchased_total = expected_purchased_total.fillna(history.revenue.sum() / history.n.sum())
    return {
        "cutoff": cutoff,
        "horizon": horizon,
        "baseline_wape": wape(valid.revenue, valid.estimate),
        "given_actual_orders_wape": wape(valid.revenue, valid.n * expected_purchased_total),
        "given_actual_paid_orders_wape": wape(valid.revenue, valid.paid * expected_basket),
    }


if __name__ == "__main__":
    result = pd.DataFrame([
        audit("2026-08-30", 31),
        audit("2026-09-11", 7),
        audit("2026-09-22", 8),
    ])
    result.to_csv(HERE / "coffee_oracle.csv", index=False)
    print(result.to_string(index=False))
