"""Needs the built models and database (run setup/run_storebrain.sh first)."""
import pytest

from src.common.paths import MODELS, ROOT

pytestmark = pytest.mark.skipif(not (MODELS / "recommender.joblib").exists(), reason="StoreBrain models not built")


def test_customer_profile_and_unknown_customer():
    from src.storebrain.serving import customer_profile
    p = customer_profile(12347)
    assert p["orders"] > 0 and p["revenue_gbp"] > 0 and 0 <= p["churn_score"] <= 1 and p["segment"] != "not assigned"
    assert p["predicted_spend_next_90_days_gbp"] >= 0 and len(p["churn_drivers"]) == 3
    assert not any(d["feature"].startswith("season_") for d in p["churn_drivers"])          # the calendar is no personal reason
    assert "error" in customer_profile(1)


def test_high_risk_means_the_riskiest_fifth():
    from src.storebrain.serving import _state, customer_profile
    rank = _state()["churn_rank"].sort_values()
    assert 0.19 < (rank > 0.8).mean() < 0.21
    assert customer_profile(int(rank.index[-1]))["churn_risk_band"] == "high"
    assert customer_profile(int(rank.index[len(rank) // 2]))["churn_risk_band"] == "normal"


def test_product_search_and_recommendations():
    from src.storebrain.serving import find_product, recommend, top_churn_risk
    hits = find_product("regency teacup")
    assert hits and "TEACUP" in hits[0]["description"]
    assert find_product("regency teacups") == hits and find_product("cake cases") and find_product("glass")
    recs = recommend(hits[0]["stock_code"], 5)
    assert len(recs) == 5 and hits[0]["stock_code"] not in [r["stock_code"] for r in recs]
    assert recommend("NOPE") == []
    top = top_churn_risk(5)
    assert len(top) == 5 and top["churn_score"].is_monotonic_decreasing


def test_every_dashboard_page_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "src" / "storebrain" / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    pages = at.sidebar.radio[0].options
    assert len(pages) >= 5
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {at.exception}"


@pytest.mark.skipif(not (MODELS / "distilbert_sentiment").exists(), reason="ReviewLens models not built")
def test_review_models():
    from src.reviewlens.serving import autocomplete, headline, sentiment
    assert sentiment("Wonderful, I love it, great quality")["label"] == "positive"
    assert sentiment("Awful. Broke after a day. Waste of money.")["label"] == "negative"
    assert "error" in sentiment("   ")
    assert len(autocomplete("white hanging")) == 3 and autocomplete("") == []
    title = headline("This lantern is lovely and very well made, my mother was delighted with it.")
    assert title and len(title.split()) <= 16


def test_chat_app_only_staff_can_approve_a_refund(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage
    from streamlit.testing.v1 import AppTest

    from src.shoppilot import llm, orders
    script = [AIMessage("", tool_calls=[{"name": "request_refund", "id": "1",
                                         "args": {"invoice": "489434", "amount_gbp": 10, "reason": "broken"}}]),
              AIMessage("Your refund is recorded.")]
    fake = llm.ScriptedChatModel(script=script, calls=[])
    monkeypatch.setattr(llm, "get_model", lambda *a, **k: fake)
    monkeypatch.setattr(orders, "LEDGER", tmp_path / "refunds.db")

    at = AppTest.from_file(str(ROOT / "src" / "shoppilot" / "app.py"), default_timeout=180).run()
    at.chat_input[0].set_value("Please refund 10 pounds of order 489434, it broke").run()
    assert not at.exception, at.exception
    assert not [b for b in at.button if b.label in ("Approve", "Refuse")]          # the customer cannot decide
    assert orders.refunded_so_far("489434", tmp_path / "refunds.db") == 0

    at.sidebar.radio[0].set_value("staff").run()
    approve = next(b for b in at.button if b.label == "Approve")
    assert approve.disabled                                                        # a name is required
    at.sidebar.text_input[0].set_value("Asha").run()
    next(b for b in at.button if b.label == "Approve").click().run()
    assert not at.exception, at.exception
    assert orders.refunded_so_far("489434", tmp_path / "refunds.db") == 10


@pytest.mark.skipif(not (MODELS / "distilbert_sentiment").exists(), reason="ReviewLens models not built")
def test_reviewlens_page():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "src" / "reviewlens" / "app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    assert at.metric[0].label == "positive"                        # the example review is scored on load
    assert any("background" in h.proto.body for h in at.get("html"))  # and its words are highlighted
    at.button[0].click().run()                                     # headline on request
    assert not at.exception, at.exception
