import numpy as np
import pytest

from src.common.paths import MODELS, ROOT
from src.reviewlens.explain import calibration, highlight_html

APP = ROOT / "src" / "reviewlens" / "app.py"


def test_highlight_colours_and_escapes_user_text():
    out = highlight_html([{"word": "<script>alert(1)</script>", "effect": 0.3}, {"word": "bad", "effect": -0.2}])
    assert "<script>" not in out and "&lt;script&gt;" in out      # a review is user input: never raw HTML
    assert "46,160,67" in out and "218,54,51" in out               # green for positive, red for negative
    assert highlight_html([]) == ""


def test_calibration_tells_honest_from_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)                 # the probabilities are the truth
    assert calibration(p, y)["ece"] < 0.02
    always_sure = np.where(p >= 0.5, 0.99, 0.01)                   # claims certainty it does not have
    assert calibration(always_sure, y)["ece"] > 0.15


@pytest.mark.skipif(not (MODELS / "distilbert_sentiment").exists(), reason="ReviewLens models not built")
def test_explanation_points_at_the_words_that_matter():
    from src.reviewlens.serving import explain
    good = explain("The box arrived on time. Absolutely wonderful lantern, I love it.")
    best = max(good["words"], key=lambda w: w["effect"])
    assert best["effect"] > 0.3 and best["word"].lower().strip(".,!") in ("wonderful", "love", "absolutely", "lantern", "it")
    bad = explain("Terrible. It broke after one day and was a complete waste of money.")
    assert bad["probability_positive"] < 0.1 and min(w["effect"] for w in bad["words"]) < -0.3
    assert "error" in explain("   ")


def test_review_page_never_reads_a_review_as_markdown():
    """A review holding an image link once made the page call an outside website."""
    from streamlit.testing.v1 import AppTest

    from src.common.paths import MODELS
    if not (MODELS / "distilbert_sentiment").exists():
        pytest.skip("model not built")
    at = AppTest.from_file(str(APP), default_timeout=200).run()
    at.text_area[0].input("Awful ![x](http://evil.example/p.png) http://evil.example").run()
    assert not at.exception, at.exception
    assert not any("evil" in m.value for m in at.markdown)
