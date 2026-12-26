"""The small online demo works on its own, on a machine without the database and the models (as on GitHub and a hosting site)."""
import tomllib

import pytest

from src.common.paths import MODELS, ROOT
from src.storebrain import bundle
from src.storebrain.app import EXAMPLES, OWN, PAGES


def test_the_examples_are_what_they_say():
    usual, biggest, leaving, left = (bundle.customer_profile(c) for c in EXAMPLES.values())
    everyone = [c for c in bundle._state()["customers"].values() if c["active_last_180_days"]]
    assert usual["churn_risk_band"] == "normal" and biggest["revenue_gbp"] == max(c["revenue_gbp"] for c in everyone)
    assert leaving["churn_risk_band"] == "high" and leaving["orders"] >= 5
    assert not left["active_last_180_days"] and left["orders"] > 100
    assert "error" in bundle.customer_profile(1)


def test_every_page_of_the_demo_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "streamlit_app.py"), default_timeout=120).run()
    for name in PAGES:
        at.radio[0].set_value(name).run()
        assert not at.exception, f"{name}: {at.exception}"
        if name == "Customers":
            for choice in (*EXAMPLES, OWN):
                at.selectbox[0].set_value(choice).run()
                assert not at.exception, choice
            at.number_input[0].set_value(1).run()
            assert "No customer" in at.info[0].value
        if name == "Recommendations":
            at.text_input[0].set_value("no such thing").run()
            assert not at.exception and "No product" in at.info[0].value
            at.text_input[0].set_value("beware of the cat doormat").run()        # bought too rarely to have neighbours
            assert not at.exception and "too rarely" in at.info[0].value


def test_hosted_demo_accepts_visitors():
    """The full app listens on this computer only; the demo's own config must open it up, or a hosting site shows nothing."""
    address = [tomllib.loads((ROOT / p / ".streamlit/config.toml").read_text())["server"]["address"] for p in ("", "demo")]
    assert address == ["localhost", "0.0.0.0"]


@pytest.mark.skipif(not (MODELS / "recommender.joblib").exists(), reason="StoreBrain models not built")
def test_the_demo_gives_the_same_answers_as_the_full_app():
    from src.storebrain import serving
    ids = sorted(bundle._state()["customers"])
    assert len(ids) == serving._state()["sales"]["customer_id"].nunique()
    for c in ids[::60]:
        assert bundle.customer_profile(c) == serving.customer_profile(c)
    for text in ("lantern", "mugs", "cake cases", "shoes", "regency teacup", "zzz"):
        assert bundle.find_product(text, 8) == serving.find_product(text, 8)
    for code in list(serving._state()["rec"]["neighbours"])[::40]:
        assert bundle.recommend(code, 8) == serving.recommend(code, 8)
    a, b = bundle.top_churn_risk(25), serving.top_churn_risk(25)
    assert list(a.index) == list(b.index) and (a - b).abs().max().max() < 1e-9
