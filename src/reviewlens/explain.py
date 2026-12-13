"""Step 2.7 - looking inside the sentiment model: why it says what it says, how sure it is, and where it is wrong.

1. Explanation of one answer: which words pushed it towards positive or negative (`serving.explain`), by two methods:
   leaving each word out alone, and fitting each word's contribution from many random subsets of words (LIME-style).
2. Is the explanation faithful? On held-out reviews, delete the 3 words the explanation calls the strongest evidence
   for the answer and see how much confidence is lost, against deleting 3 random words. Both methods are scored.
3. Calibration: when the model says 90% sure, is it right 90% of the time?
4. The most confident mistakes, to read by eye.

Run:  REVIEWLENS_DEVICE=cuda setup/py.sh -m src.reviewlens.explain
"""

import html

import numpy as np

from src.common.report import save_fig, save_json
from src.reviewlens.data import load_sample
from src.reviewlens.serving import explain, positive_probabilities

SEED = 0


def highlight_html(words: list) -> str:
    """Words coloured green (towards positive) or red (towards negative); the stronger the effect, the darker.
    The text comes from a user, so every word is escaped. Show the result with st.html, not st.markdown:
    markdown would act on images and links inside the words."""
    top = max((abs(w["effect"]) for w in words), default=0) or 1.0
    parts = []
    for w in words:
        a = min(1.0, abs(w["effect"]) / top) * 0.75
        colour = f"rgba(46,160,67,{a:.2f})" if w["effect"] > 0 else f"rgba(218,54,51,{a:.2f})"
        parts.append(f'<span style="background:{colour};padding:1px 3px;border-radius:3px" title="{w["effect"]:+.3f}">{html.escape(w["word"])}</span>')
    return " ".join(parts)


def calibration(p_pos, y, bins=10):
    """Confidence in the answer it gave (always >= 0.5) against how often that answer was right."""
    pred = (p_pos >= 0.5).astype(int)
    conf = np.where(pred == 1, p_pos, 1 - p_pos)
    right = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1.0 else (conf <= hi))
        if m.sum():
            rows.append({"confidence_from": round(lo, 2), "reviews": int(m.sum()), "mean_confidence": float(conf[m].mean()),
                         "accuracy": float(right[m].mean())})
            ece += m.mean() * abs(conf[m].mean() - right[m].mean())
    return {"ece": float(ece), "bins": rows}


def deletion_test(texts, method, n_delete=3, max_words=60, seed=SEED):
    """Delete words according to the explanation and measure how far confidence in the original answer falls."""
    rng = np.random.default_rng(seed)
    explained = [explain(t, max_words, method=method) for t in texts]
    arms = {"strongest evidence for the answer": [], "random words": [], "strongest evidence against the answer": []}
    rows = []
    for t, e in zip(texts, explained):
        words = [w["word"] for w in e["words"]]
        sign = 1 if e["probability_positive"] >= 0.5 else -1            # +1: the answer is "positive"
        support = np.array([sign * w["effect"] for w in e["words"]])    # > 0: this word supports the answer
        picks = {"strongest evidence for the answer": np.argsort(-support)[:n_delete],
                 "random words": rng.choice(len(words), min(n_delete, len(words)), replace=False),
                 "strongest evidence against the answer": np.argsort(support)[:n_delete]}
        for arm, idx in picks.items():
            rows.append((arm, " ".join(w for i, w in enumerate(t.split()) if i >= max_words or i not in set(idx.tolist())), sign, e["probability_positive"]))
    p_after = positive_probabilities([r[1] for r in rows])
    for (arm, _, sign, p_before), p in zip(rows, p_after):
        conf_before = p_before if sign == 1 else 1 - p_before
        conf_after = p if sign == 1 else 1 - p
        arms[arm].append((conf_before - conf_after, conf_after < 0.5))
    return {arm: {"mean_confidence_lost": float(np.mean([d for d, _ in v])), "answer_flipped_share": float(np.mean([f for _, f in v]))}
            for arm, v in arms.items()}


def main():
    import matplotlib.pyplot as plt
    df = load_sample()
    te = df[df["split"] == "test"].reset_index(drop=True)
    p = np.array(positive_probabilities(list(te["text"])))
    y = te["label"].values
    cal = calibration(p, y)

    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    wrong = np.where(pred != y)[0]
    sure_wrong = wrong[np.argsort(-conf[wrong])]
    errors = {"count": int(len(wrong)), "rate": float(len(wrong) / len(te)),
              "confident_95_plus": int((conf[wrong] >= 0.95).sum()),
              "share_of_errors_that_were_confident": float((conf[wrong] >= 0.95).mean()),
              "most_confident_mistakes": [{"review": te["text"][i][:230], "title": te["title"][i],
                                           "true": "positive" if y[i] else "negative", "model_said": "positive" if pred[i] else "negative",
                                           "confidence": round(float(conf[i]), 3)} for i in sure_wrong[:6]]}

    short = te[te["text"].str.split().str.len().between(8, 60)].sample(300, random_state=SEED)
    deletion = {m: deletion_test(list(short["text"]), m) for m in ("leave-one-out", "sampled")}

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    xs = [b["mean_confidence"] for b in cal["bins"]]
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="perfectly calibrated")
    ax.plot(xs, [b["accuracy"] for b in cal["bins"]], "o-", label="DistilBERT")
    ax.set_xlabel("how sure the model said it was")
    ax.set_ylabel("how often it was right")
    ax.set_title("Is the confidence honest? (6,000 held-out reviews)")
    ax.legend()
    save_fig("reviewlens", "sentiment_calibration", fig)

    out = {"reviews_scored": int(len(te)), "accuracy": float((pred == y).mean()), "calibration": cal, "errors": errors,
           "deletion_test": {"reviews": int(len(short)), "words_deleted": 3, "methods": deletion,
                             "note": "reviews of 8-60 words; only the first 60 words can be explained"}}
    save_json("reviewlens", "explain", out)
    print("accuracy", out["accuracy"], "ece", cal["ece"], "\n", deletion, "\n", errors["count"], errors["confident_95_plus"])


if __name__ == "__main__":
    main()
