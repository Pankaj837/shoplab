"""The most important tests of the project: a snapshot must never see the future."""
import pandas as pd

from src.storebrain.data import FEATURES, HORIZON_DAYS, TEST_CUTOFFS, TRAIN_CUTOFFS, VAL_CUTOFFS, snapshot


def make_sales():
    rows = [
        # invoice, stock, qty, date, price, customer, country, revenue
        ("A1", "10001", 2, "2011-01-10", 5.0, 1, "United Kingdom", 10.0),
        ("A2", "10002", 1, "2011-02-10", 7.0, 1, "United Kingdom", 7.0),
        ("A3", "10001", 4, "2011-03-20", 5.0, 1, "United Kingdom", 20.0),   # after the cutoff
        ("B1", "10003", 1, "2011-01-05", 9.0, 2, "France", 9.0),
    ]
    cols = ["invoice", "stock_code", "quantity", "invoice_date", "price", "customer_id", "country", "revenue"]
    df = pd.DataFrame(rows, columns=cols)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    return df


def make_returns():
    cols = ["invoice", "stock_code", "quantity", "invoice_date", "price", "customer_id", "country", "revenue"]
    return pd.DataFrame(columns=cols).astype({"invoice_date": "datetime64[ns]", "customer_id": "Int64"})


def test_features_ignore_the_future():
    sales, returns = make_sales(), make_returns()
    snap = snapshot(sales, returns, "2011-03-01").set_index("customer_id")
    assert snap.loc[1, "orders_total"] == 2
    assert snap.loc[1, "revenue_total"] == 17.0          # the 20.0 order is after the cutoff
    assert snap.loc[1, "recency_days"] == 19
    # label: customer 1 orders again inside the 90 days, customer 2 does not
    assert snap.loc[1, "churned"] == 0 and snap.loc[1, "future_spend"] == 20.0
    assert 2 in snap.index and snap.loc[2, "churned"] == 1


def test_changing_the_future_changes_no_feature():
    sales, returns = make_sales(), make_returns()
    changed = sales.copy()
    changed.loc[changed["invoice"] == "A3", ["quantity", "revenue"]] = [400, 2000.0]
    a = snapshot(sales, returns, "2011-03-01")[FEATURES]
    b = snapshot(changed, returns, "2011-03-01")[FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_time_split_has_no_overlap():
    last_train_window_end = max(TRAIN_CUTOFFS) + pd.Timedelta(days=HORIZON_DAYS)
    assert last_train_window_end <= min(VAL_CUTOFFS)
    assert max(VAL_CUTOFFS) + pd.Timedelta(days=HORIZON_DAYS) <= min(TEST_CUTOFFS)
