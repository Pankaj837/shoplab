"""The numbers on the front page must be the numbers in the report files, so the two cannot drift apart."""
import json
import re

import pytest

from src.common.paths import REPORT_DIRS, ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


def report(project, name):
    return json.loads((REPORT_DIRS[project] / f"{name}.json").read_text(encoding="utf-8"))


def row(start):
    return next(line for line in README.splitlines() if line.startswith(f"| {start}"))


def near(value, text, label, points):
    """Training on a GPU is not repeatable to the last decimal, so a rebuilt model may move a little. The number on the
    front page must be within `points` percentage points of the one in the report."""
    printed = re.search(rf"([0-9]+(?:\.[0-9]+)?)%\**\s*\(?{re.escape(label)}", text)
    assert printed, f"no number before {label!r} in: {text}"
    assert abs(float(printed.group(1)) - value * 100) <= points, (label, printed.group(1), value)


def test_machine_learning_rows():
    churn = report("storebrain", "classification")["churned"]
    assert f"**{churn['test_metrics_winner']['roc_auc']:.3f}** for the train-only" in row("Which customers")
    assert f"{churn['test_auc_of_one_feature_baseline']:.3f} using only" in row("Which customers")
    fair = report("storebrain", "fair_checks")
    assert f"{fair['churn']['simple_auc']:.3f} for a simple" in row("Which customers")
    assert f"**{fair['churn']['deployed_auc']:.3f}** (deployed" in row("Which customers")
    spend = report("storebrain", "clv_probabilistic")["spend"]["test"]
    text = row("What a customer will spend")
    for key in ("average of those two", "rule: next 90 days = last 90 days", "mean of training months"):
        assert f"£{spend[key]['mae_gbp']:.0f}" in text, key
    hits = report("storebrain", "basket")["recommender_hit_rate_at_10"]
    text = row("Product recommendations")
    assert f"**{hits['item-item cosine']['hit_rate']:.1%}**" in text and f"{hits['most popular items']['hit_rate']:.1%}" in text
    one = fair["recommend_from_one_product"]
    assert f"{one['item-item cosine']['hit_rate_top_10']:.1%} from one product" in text
    assert f"and {one['most popular items']['hit_rate_top_10']:.1%} recommending" in text


def test_the_spend_decision_names_the_models_that_had_a_lower_validation_error():
    from src.storebrain.make_results import clv_section
    clv, reg = report("storebrain", "clv_probabilistic"), report("storebrain", "regression")
    text = "\n".join(clv_section(clv, reg))
    assert text in (ROOT / "1-storebrain" / "RESULTS.md").read_text(encoding="utf-8")
    shipped = clv["spend"]["validation"]["average of those two"]["mae_gbp"]
    for m in reg["leaderboard_validation"]:
        if m["val_mae_gbp"] < shipped:                     # "lowest" holds only among the methods compared in section 3b
            assert f"{m['model']} GBP {m['val_mae_gbp']:.0f}" in text, m["model"]


def test_the_log_step_note_names_the_models_that_take_the_log_step():
    for name in ("lightgbm", "xgboost", "catboost", "shap"):
        pytest.importorskip(name)
    import numpy as np

    from src.storebrain import classification, regression
    from src.storebrain.make_results import LOG_STEP_MODELS

    def logs_season(model):
        first = model.steps[0][1] if hasattr(model, "steps") else None
        return hasattr(first, "steps") and getattr(first.steps[0][1], "func", None) is np.log1p
    zoo, _ = regression.model_zoo()
    models = {**{n: m for n, (m, _) in zoo.items() if not n.startswith("simple linear")},   # that one sees revenue_90 only
              **{n: m for n, (m, _) in classification.zoo(1.0).items()}}
    assert {n for n, m in models.items() if logs_season(m)} == LOG_STEP_MODELS


def test_deep_learning_rows():
    near(report("reviewlens", "transformer_sentiment")["accuracy"], row("Review positive"), "DistilBERT", 0.5)
    rnn = report("reviewlens", "rnn_models")
    chosen = next(r for r in rnn["results"] if r["model"] == rnn["best"])           # picked on validation, not on test
    near(chosen["accuracy"], row("Review positive"), "best recurrent", 1.5)
    pixels, own, resnet = (r["test_accuracy"] for r in report("reviewlens", "vision")["results"])
    near(resnet, row("Clothing photos"), "ResNet18", 0.5)
    near(own, row("Clothing photos"), "own CNN", 0.5)
    near(pixels, row("Clothing photos"), "pixels", 0.5)


def test_assistant_rows():
    unseen, chat = report("shoppilot", "unseen_eval"), report("shoppilot", "chat_eval")
    search = unseen["search"]
    text = row("Finding the right help page")
    assert f"**{search['vector (Chroma)']['hit@1']:.0%}**" in text and f"{search['keyword (BM25)']['hit@1']:.0%} keyword" in text
    tools = unseen["tools"]
    assert f"**{tools['accuracy']:.0%}** of {tools['n']} requests" in row("Agent picks")
    answers = unseen["answers"]
    assert f"**{answers['key_fact_rate']:.0%}** of {answers['n']} questions" in row("Answer contains")
    small = report("shoppilot", "unseen_eval__qwen2.5_3b")
    assert f"{small['tools']['accuracy']:.0%} with" in row("Agent picks") and f"{small['answers']['key_fact_rate']:.0%} with" in row("Answer contains")
    now, before = chat["with the rule"], chat["without the rule"]
    assert f"**{now['key_fact_rate']:.0%}** of {now['n']} messages" in row("Agent answer")
    assert f"{sum(r['has_key_fact'] for r in before['rows'])} of {before['n']} before" in row("Agent answer")
    practised = [report("shoppilot", "rag_eval")["results"]["vector (Chroma)"]["hit@1"], report("shoppilot", "tool_eval")["accuracy"],
                 report("shoppilot", "answer_eval")["key_fact_rate"]]
    assert "read {:.0%}, {:.0%} and {:.0%}".format(*practised) in README


def test_a_chat_answer_counts_only_when_it_gives_the_fact():
    from src.shoppilot.key_facts import has_key_fact
    tracking = ["tracking number", "emailed on dispatch"]                  # shipping-uk: "Every parcel has a tracking number"
    assert not has_key_fact("I don't have access to real-time tracking or location data for your orders.", tracking)
    assert not has_key_fact("The help pages do not cover tracking your box's current location.", tracking)
    assert has_key_fact("Every parcel has a Tracking Number, emailed on dispatch.", tracking)
    assert not has_key_fact("We will handle it with care.", ["hand wash", "by hand"])
    assert not has_key_fact("A refund of £15.99 for order 489434.", ["15 percent", "15%"])
    assert has_key_fact("The unit price falls by about 15% at 48 units.", ["15 percent", "15%"])


def test_the_chat_scores_are_the_stored_answers_scored_with_the_key_phrases():
    from src.shoppilot.key_facts import has_key_fact, has_phrase
    for name, rep in (("chat_practice", "chat_practice_eval"), ("chat_unseen", "chat_eval")):
        questions = json.loads((ROOT / "3-shoppilot" / f"{name}.json").read_text(encoding="utf-8"))["on_the_pages"]
        for q in questions:                                                     # repeating the question back earns nothing
            assert not any(has_phrase(q["question"], w) for w in q["any_of"]), q["question"]
        stored = report("shoppilot", rep)
        for block in (stored["without the rule"], stored["with the rule"]):
            scored = [has_key_fact(r["answer"], q["any_of"]) for r, q in zip(block["rows"], questions, strict=True)]
            assert [r["has_key_fact"] for r in block["rows"]] == scored, name
            assert block["key_fact_rate"] == sum(scored) / len(scored), name


@pytest.mark.parametrize("task,start", [
    ("churn: deployed model, ROC-AUC", "Which customers"),
    ("recommendations: hidden item in top 10", "Product recommendations"),
    ("reviews: DistilBERT accuracy", "Review positive"),
    ("clothing photos: best accuracy", "Clothing photos"),
])
def test_the_ranges_on_the_front_page(task, start):
    rows = {r["task"]: r for r in report("shipit", "uncertainty")["rows"]}
    assert rows[task]["95% range"] in row(start)
    assert rows[task]["measured"] in row(start)


def test_every_local_link_on_the_front_page_exists():
    import re
    for target in re.findall(r"\]\(([^)#]+)\)", README):
        if not target.startswith("http"):
            assert (ROOT / target).exists(), target


def test_share_range_is_the_wilson_interval():
    from src.shipit.uncertainty import share_range
    lo, hi = share_range(0.5, 100)
    assert lo == pytest.approx(0.4038, abs=5e-4) and hi == pytest.approx(0.5962, abs=5e-4)
