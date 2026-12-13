"""ROUGE scores written by hand (unigram, bigram, longest common subsequence), F1 version."""
from collections import Counter


def _f1(overlap, n_pred, n_ref):
    if overlap == 0 or n_pred == 0 or n_ref == 0:
        return 0.0
    p, r = overlap / n_pred, overlap / n_ref
    return 2 * p * r / (p + r)


def rouge_n(pred, ref, n):
    grams = lambda t: Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))  # noqa: E731
    p, r = grams(pred), grams(ref)
    return _f1(sum((p & r).values()), sum(p.values()), sum(r.values()))


def lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred, ref):
    return _f1(lcs_len(pred, ref), len(pred), len(ref))


def rouge_all(preds, refs):
    """preds, refs: lists of token lists. Returns mean ROUGE-1, ROUGE-2, ROUGE-L."""
    n = len(preds)
    return {"rouge1": sum(rouge_n(p, r, 1) for p, r in zip(preds, refs)) / n,
            "rouge2": sum(rouge_n(p, r, 2) for p, r in zip(preds, refs)) / n,
            "rougeL": sum(rouge_l(p, r) for p, r in zip(preds, refs)) / n}
