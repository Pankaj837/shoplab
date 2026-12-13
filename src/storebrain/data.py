"""Reading the store database and building customer snapshots.

A snapshot is one customer on one cutoff date: features use ONLY rows before the cutoff,
labels use ONLY the 90 days after it. This is what keeps the models honest (no leakage).
"""
import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd

from src.common.paths import DB_PATH

HORIZON_DAYS = 90
ACTIVE_DAYS = 180          # a customer is "active" if they ordered in the last 180 days
# Time split. Training windows end before the validation cutoff; validation windows end before test.
TRAIN_CUTOFFS = list(pd.date_range("2010-06-01", "2011-03-01", freq="MS"))
VAL_CUTOFFS = [pd.Timestamp("2011-06-01")]
TEST_CUTOFFS = [pd.Timestamp("2011-09-01")]

FEATURES = [
    "orders_total", "recency_days", "tenure_days", "revenue_total", "avg_order_value",
    "units_total", "distinct_products", "orders_30", "orders_90", "orders_180",
    "revenue_90", "revenue_180", "avg_gap_days", "overdue_ratio",
    "return_lines", "return_unit_ratio", "is_uk",
    "season_sin", "season_cos",          # where in the year the cutoff falls (Q4 is the peak)
]


def connect(path=DB_PATH):
    return sqlite3.connect(path)


@lru_cache(maxsize=1)
def load_tables():
    with connect() as con:
        sales = pd.read_sql("SELECT * FROM sales", con, parse_dates=["invoice_date"])
        returns = pd.read_sql("SELECT * FROM returns", con, parse_dates=["invoice_date"])
        products = pd.read_sql("SELECT * FROM products", con, parse_dates=["first_sold"])
    return sales, returns, products


def snapshot(sales, returns, cutoff, with_labels=True):
    """Customer features at `cutoff` (and 90-day labels when with_labels)."""
    cutoff = pd.Timestamp(cutoff)
    known = sales[sales["customer_id"].notna()]
    past = known[known["invoice_date"] < cutoff]
    if past.empty:
        return pd.DataFrame(columns=["customer_id", *FEATURES])
    days_ago = (cutoff - past["invoice_date"]).dt.days
    past = past.assign(d=days_ago)

    g = past.groupby("customer_id")
    base = pd.DataFrame({
        "orders_total": g["invoice"].nunique(),
        "revenue_total": g["revenue"].sum(),
        "units_total": g["quantity"].sum(),
        "distinct_products": g["stock_code"].nunique(),
        "first": g["invoice_date"].min(),
        "last": g["invoice_date"].max(),
        "is_uk": g["country"].agg(lambda s: int((s == "United Kingdom").mean() > 0.5)),
    })
    for days in (30, 90, 180):
        recent = past[past["d"] <= days]
        base[f"orders_{days}"] = recent.groupby("customer_id")["invoice"].nunique()
        if days != 30:
            base[f"revenue_{days}"] = recent.groupby("customer_id")["revenue"].sum()
    base = base.fillna({c: 0 for c in ("orders_30", "orders_90", "orders_180", "revenue_90", "revenue_180")})
    base["recency_days"] = (cutoff - base["last"]).dt.days
    base["tenure_days"] = (cutoff - base["first"]).dt.days
    base["avg_order_value"] = base["revenue_total"] / base["orders_total"]
    base["avg_gap_days"] = np.where(base["orders_total"] > 1,
                                    (base["last"] - base["first"]).dt.days / (base["orders_total"] - 1).clip(lower=1),
                                    base["tenure_days"])
    base["overdue_ratio"] = base["recency_days"] / base["avg_gap_days"].clip(lower=1)

    past_ret = returns[(returns["customer_id"].notna()) & (returns["invoice_date"] < cutoff)]
    rg = past_ret.groupby("customer_id")
    base["return_lines"] = rg.size().reindex(base.index).fillna(0)
    returned_units = (-rg["quantity"].sum()).reindex(base.index).fillna(0)
    base["return_unit_ratio"] = returned_units / base["units_total"].clip(lower=1)

    base = base[base["recency_days"] <= ACTIVE_DAYS].copy()   # only active customers are scored
    out = base[[f for f in FEATURES if not f.startswith("season_")]].copy()
    out.index.name = "customer_id"
    out = out.reset_index()
    out["customer_id"] = out["customer_id"].astype(int)
    out["cutoff"] = cutoff
    angle = 2 * np.pi * cutoff.day_of_year / 365.25
    out["season_sin"], out["season_cos"] = np.sin(angle), np.cos(angle)
    out = out[["customer_id", *FEATURES, "cutoff"]]

    if with_labels:
        end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
        fut = known[(known["invoice_date"] >= cutoff) & (known["invoice_date"] < end)]
        fut_orders = fut.groupby("customer_id")["invoice"].nunique()
        fut_spend = fut.groupby("customer_id")["revenue"].sum()
        fut_ret = returns[(returns["customer_id"].notna()) & (returns["invoice_date"] >= cutoff)
                          & (returns["invoice_date"] < end)].groupby("customer_id").size()
        ids = out["customer_id"]
        out["future_orders"] = ids.map(fut_orders).fillna(0).values
        out["future_spend"] = ids.map(fut_spend).fillna(0).values
        out["churned"] = (out["future_orders"] == 0).astype(int)
        out["will_return"] = (ids.map(fut_ret).fillna(0).values > 0).astype(int)
    return out


def build_split(sales, returns):
    """train / validation / test frames. Each is a stack of snapshots."""
    def stack(cutoffs):
        return pd.concat([snapshot(sales, returns, c) for c in cutoffs], ignore_index=True)
    return stack(TRAIN_CUTOFFS), stack(VAL_CUTOFFS), stack(TEST_CUTOFFS)


def latest_features(sales, returns):
    """Scoring table for today: features as of the day after the last sale."""
    end = sales["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    return snapshot(sales, returns, end, with_labels=False)
