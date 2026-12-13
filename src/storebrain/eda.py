"""Step 1.1 - explore the store: charts, and statistics that answer a real question.

Run:  setup/py.sh -m src.storebrain.eda
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.common.report import save_fig, save_json
from src.storebrain.data import load_tables


def bootstrap_median_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    sales, returns, products = load_tables()
    out = {}

    # --- revenue over time
    monthly = sales.set_index("invoice_date")["revenue"].resample("MS").sum()
    monthly = monthly[:-1] if sales["invoice_date"].max().day < 28 else monthly  # last month is partial
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(monthly.index, monthly.values / 1e3, marker="o")
    ax.set_title("Monthly revenue (thousand GBP) - strong Q4 peak")
    ax.set_ylabel("GBP thousand")
    save_fig("storebrain", "eda_monthly_revenue", fig)
    out["monthly_revenue_peak_month"] = str(monthly.idxmax().date())
    out["q4_share_of_year_2010"] = float(
        monthly["2010-10":"2010-12"].sum() / monthly["2010-01":"2010-12"].sum())

    # --- countries
    by_country = sales.groupby("country")["revenue"].sum().sort_values(ascending=False)
    out["uk_revenue_share"] = float(by_country["United Kingdom"] / by_country.sum())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    by_country.head(10)[::-1].div(1e3).plot.barh(ax=ax)
    ax.set_title("Revenue by country, top 10 (thousand GBP)")
    save_fig("storebrain", "eda_countries", fig)

    # --- long tail of customers and of products
    per_customer = sales.dropna(subset=["customer_id"]).groupby("customer_id")["revenue"].sum().sort_values(ascending=False)
    top1pct = per_customer.head(max(1, len(per_customer) // 100)).sum() / per_customer.sum()
    top10pct = per_customer.head(len(per_customer) // 10).sum() / per_customer.sum()
    out["top1pct_customers_revenue_share"] = float(top1pct)
    out["top10pct_customers_revenue_share"] = float(top10pct)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(np.log10(per_customer.clip(lower=1)), bins=40)
    axes[0].set_title("Customer lifetime revenue (log10 GBP)")
    axes[1].hist(np.log10(sales["price"]), bins=40)
    axes[1].set_title("Unit price (log10 GBP)")
    save_fig("storebrain", "eda_long_tails", fig)

    # --- when do people buy
    s = sales.assign(dow=sales["invoice_date"].dt.day_of_week, hour=sales["invoice_date"].dt.hour)
    heat = s.pivot_table(index="dow", columns="hour", values="invoice", aggfunc="nunique", fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    im = ax.imshow(heat.values, aspect="auto", cmap="viridis")
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ax.set_yticks(range(len(heat.index)), [day_names[i] for i in heat.index])
    ax.set_xticks(range(len(heat.columns)), heat.columns)
    ax.set_title("Orders by weekday and hour")
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    save_fig("storebrain", "eda_when_people_buy", fig)
    out["saturday_orders"] = int(heat.loc[5].sum()) if 5 in heat.index else 0

    # --- statistics: is a UK order bigger than an export order? (orders are skewed, so no t-test)
    orders = sales.groupby("invoice").agg(value=("revenue", "sum"), uk=("country", lambda c: c.iloc[0] == "United Kingdom"))
    uk, export = orders.loc[orders["uk"], "value"].values, orders.loc[~orders["uk"], "value"].values
    u = stats.mannwhitneyu(uk, export, alternative="two-sided")
    lo, hi = bootstrap_median_diff(uk, export)
    out["uk_vs_export_order_value"] = {
        "median_uk": float(np.median(uk)), "median_export": float(np.median(export)),
        "mannwhitney_p": float(u.pvalue), "median_diff_95ci": [lo, hi],
        "n_uk_orders": len(uk), "n_export_orders": len(export),
        "shapiro_on_log_uk_sample_p": float(stats.shapiro(np.log(np.random.default_rng(0).choice(uk[uk > 0], 4000)))[1]),
    }

    # --- statistics: do customers who buy more often spend more per order? (Spearman)
    pc = sales.dropna(subset=["customer_id"]).groupby("customer_id").agg(
        orders=("invoice", "nunique"), revenue=("revenue", "sum"))
    pc["aov"] = pc["revenue"] / pc["orders"]
    rho, p = stats.spearmanr(pc["orders"], pc["aov"])
    out["orders_vs_avg_order_value_spearman"] = {"rho": float(rho), "p": float(p)}

    out["rows"] = {"sales": len(sales), "returns": len(returns), "products": len(products),
                   "customers": int(sales["customer_id"].nunique()), "invoices": int(sales["invoice"].nunique())}
    out["return_rate_by_value"] = float(-returns["revenue"].sum() / sales["revenue"].sum())
    save_json("storebrain", "eda", out)
    print(out)


if __name__ == "__main__":
    main()
