"""StoreBrain dashboard.   Run:  setup/py.sh -m streamlit run src/storebrain/app.py"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from src.common.paths import REPORT_DIRS
from src.storebrain.bandit import OFFERS, POLICIES, TRUE_RATES

REPORTS = REPORT_DIRS["storebrain"]

PAGES = ["Overview", "Customers", "Churn risk", "Recommendations", "Offer picker", "Models"]
EXAMPLES = {"A happy regular (12347)": 12347, "The biggest spender (18102)": 18102,
            "A small customer who may be leaving (15863)": 15863, "A big customer who already left (17850)": 17850}
OWN = "Type a number"


def report(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def page(source, small=False):
    """source answers the questions: serving.py (live models) or bundle.py (answers worked out beforehand)."""
    st.set_page_config(page_title="StoreBrain", layout="wide")
    st.title("StoreBrain")
    st.caption("An online gift shop's data, explored and predicted. Real data: UCI Online Retail II "
               "(UK retailer, 2009-2011, CC BY 4.0). Offer clicks and the A/B test are simulated."
               + (" Small online version: the customer scores were worked out beforehand by the trained models. "
                  "[Code and all results](https://github.com/Pankaj837/shoplab)" if small else ""))
    wanted = st.query_params.get("page", "Customers" if small else "Overview")     # a link like ...?page=Models opens that page
    page = st.radio("Page", PAGES, index=PAGES.index(wanted) if wanted in PAGES else 0, horizontal=True, label_visibility="collapsed")

    if page == "Overview":
        eda = report("eda")
        c = st.columns(4)
        c[0].metric("Sales lines", f"{eda['rows']['sales']:,}")
        c[1].metric("Customers", f"{eda['rows']['customers']:,}")
        c[2].metric("Products", f"{eda['rows']['products']:,}")
        c[3].metric("UK share of revenue", f"{eda['uk_revenue_share']:.0%}")
        st.image(str(REPORTS / "eda_monthly_revenue.png"))
        a, b = st.columns(2)
        a.image(str(REPORTS / "eda_countries.png"))
        b.image(str(REPORTS / "eda_when_people_buy.png"))
        st.write(f"The top 1% of customers bring {eda['top1pct_customers_revenue_share']:.0%} of revenue; "
                 f"the top 10% bring {eda['top10pct_customers_revenue_share']:.0%}.")
        st.subheader("Forecast of weekly revenue")
        st.image(str(REPORTS / "ts_forecast.png"))

    elif page == "Models":
        reg, cls = report("regression"), report("classification")
        st.subheader("Next 90 days of spend per customer (regression)")
        st.caption("Scores on the validation month, used for choosing. Sorted by average error in pounds (val_mae_gbp), lowest first.")
        st.dataframe(pd.DataFrame(reg["leaderboard_validation"]).sort_values("val_mae_gbp").round(3), width="stretch", hide_index=True)
        st.image(str(REPORTS / "reg_leaderboard.png"))
        if (REPORTS / "clv_probabilistic.json").exists():
            clv = report("clv_probabilistic")
            st.subheader("A second method: how often does each customer buy, and have they left? (BG/NBD)")
            st.write("Spend in pounds on the untouched test month. The shop uses the average of gradient boosting and BG/NBD: the lowest of these methods on an earlier month "
                     "(a few models in the regression table above were lower there, but were not compared with it).")
            st.dataframe(pd.DataFrame(clv["spend"]["test"]).T.round(3), width="stretch")
            st.image(str(REPORTS / "clv_deciles.png"))
        for target in ("churned", "will_return"):
            st.subheader({"churned": "Who will stop buying in the next 90 days?", "will_return": "Who will send something back in the next 90 days?"}[target])
            m = cls[target]
            st.caption(f"The table shows validation scores, used for choosing. On the untouched test month the winner ({m['winner']}) "
                       f"scored ROC-AUC {m['test_metrics_winner']['roc_auc']:.3f}, against {m['test_auc_of_one_feature_baseline']:.3f} "
                       f"for one fact alone ({m['one_feature_baseline'].replace('_', ' ')})."
                       + (f" The shop uses a single LightGBM model, simpler to run: {report('fair_checks')['churn']['deployed_auc']:.3f}, "
                          f"against {report('fair_checks')['churn']['simple_auc']:.3f} for a simple three-number model."
                          if target == "churned" else ""))
            st.dataframe(pd.DataFrame(cls[target]["leaderboard_validation"]).round(3), width="stretch", hide_index=True)
            a, b = st.columns(2)
            a.image(str(REPORTS / f"cls_shap_{target}.png"))
            b.image(str(REPORTS / f"cls_leaderboard_{target}.png"))

    elif page == "Customers":
        st.subheader("Look up one customer")
        pick = st.selectbox("Pick an example, or type a customer number yourself", [*EXAMPLES, OWN])
        cid = EXAMPLES.get(pick) or st.number_input("Customer number (12346 to 18287)", min_value=0, value=12347, step=1)
        with st.spinner("Loading (slow only the first time)..."):
            who = source.customer_profile(int(cid))
        if "error" in who:
            st.info(who["error"])
        else:
            st.write(f"**{who['segment']}** from {who['country']}: {who['orders']} orders worth £{who['revenue_gbp']:,.0f}, "
                     f"from {who['first_order']} to {who['last_order']}. "
                     "The group comes from clustering eight facts about the whole history (how recent the last order is, "
                     "is one of them), so a customer can sit in a group whose name does not fit them.")
            if who["active_last_180_days"]:
                c = st.columns(3)
                c[0].metric("Risk of leaving", who["churn_risk_band"], help="high = among the riskiest 20% of active customers")
                c[1].metric("Riskier than this share of customers", f"{who['churn_risk_percentile']:.0%}")
                c[2].metric("Likely spend, 90 days after 9 Dec 2011", f"£{who['predicted_spend_next_90_days_gbp']:,.0f}")
                st.write("What moves the risk score most for this customer (the season is left out: it is the same for everyone):")
                st.table(pd.DataFrame([{"fact": d["feature"].replace("_", " "), "value": f"{d['value']:,.4g}", "pushes": d["pushes"]}
                                       for d in who["churn_drivers"]]))
            else:
                st.write(who["note"])
            with st.expander("All numbers"):
                st.json(who)
        seg = report("segments")
        st.subheader("Customer groups")
        st.table(pd.DataFrame([{"group": g["segment_name"], "customers": f"{g['customers']:,}", "share of customers": f"{g['share_of_customers']:.0%}",
                                "share of revenue": f"{g['share_of_revenue']:.0%}"} for g in seg["segments"]]))
        st.image(str(REPORTS / "seg_projections.png"))

    elif page == "Churn risk":
        st.write("Active customers most likely to stop buying in the 90 days after 9 December 2011, when the data ends. The score ranks customers; "
                 "it is not a probability.")
        st.dataframe(source.top_churn_risk(25).reset_index().round(3).rename(columns={
            "customer_id": "customer", "churn_score": "risk score", "recency_days": "days since last order",
            "orders_total": "orders", "revenue_total": "spent (£)"}), width="stretch", hide_index=True)

    elif page == "Recommendations":
        q = st.text_input("Search a product (try mug, christmas, cake cases)", "lantern")
        hits = source.find_product(q, 8)
        st.dataframe(pd.DataFrame(hits), width="stretch", hide_index=True)
        if not q.strip():
            st.caption("Nothing typed: these are the best sellers.")
        if not hits:
            st.info("No product has these words in its name.")
        else:
            pick = st.selectbox("Show what is bought with", [h["stock_code"] + "  " + h["description"] for h in hits])
            with_it = source.recommend(pick.split()[0], 8)
            if with_it:
                st.dataframe(pd.DataFrame(with_it), width="stretch", hide_index=True)
            else:
                st.info("This product was bought too rarely to say what goes with it.")
        basket = report("basket")
        st.subheader("Strongest 'bought together' rules")
        st.dataframe(pd.DataFrame(basket["top_rules"]).round(3), width="stretch")

    else:
        st.write("Which offer should we show? Clicks here are SIMULATED from hidden click rates. The chart counts clicks lost so far (lower is better).")
        rounds = st.slider("Offers shown", 200, 5000, 2000, step=200)
        chosen = st.multiselect("Policies", [p.name for p in POLICIES], default=["random", "UCB (small bonus, c=0.1)", "Thompson sampling"])
        rows = {}
        for p in POLICIES:
            if p.name not in chosen:
                continue
            rng = np.random.default_rng(1)
            pol, total, curve = p(len(TRUE_RATES), rng), 0.0, []
            for t in range(rounds):
                arm = pol.choose(t)
                pol.update(arm, float(rng.random() < TRUE_RATES[arm]))
                total += TRUE_RATES.max() - TRUE_RATES[arm]
                curve.append(total)
            rows[p.name] = curve
        if rows:
            st.line_chart(pd.DataFrame(rows))
        st.caption(f"Hidden best offer: {OFFERS[int(np.argmax(TRUE_RATES))]}. This is one simulated run, so luck matters; "
                   "the chart below is the average of 100 runs. Regret means clicks lost.")
        st.image(str(REPORTS / "bandit_regret.png"))
        st.subheader("Planning an A/B test (simulated)")
        st.image(str(REPORTS / "abtest.png"))


if __name__ == "__main__":
    from src.storebrain import serving
    page(serving)
