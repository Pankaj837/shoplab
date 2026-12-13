from src.reviewlens.metrics import lcs_len, rouge_all, rouge_l, rouge_n


def test_rouge_known_values():
    pred = "the cat sat".split()
    ref = "the cat sat down".split()
    assert abs(rouge_n(pred, ref, 1) - 2 * 1.0 * 0.75 / 1.75) < 1e-9     # precision 1, recall 3/4
    assert rouge_n(pred, ref, 2) > 0 and rouge_n(pred, ["x"], 1) == 0
    assert lcs_len("a b c d".split(), "a c d".split()) == 3
    assert rouge_l(ref, ref) == 1.0


def test_rouge_all_averages():
    scores = rouge_all([["a", "b"], ["c"]], [["a", "b"], ["d"]])
    assert abs(scores["rouge1"] - 0.5) < 1e-9
