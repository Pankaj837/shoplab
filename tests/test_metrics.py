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


def test_guessing_unknown_words_earns_nothing_in_the_search_box():
    import torch

    from src.reviewlens.autocomplete import DEV, UNK, topk_accuracy

    class AlwaysUnknownThenFive(torch.nn.Module):
        def forward(self, x, lengths):
            out = torch.zeros(len(x), 8, device=DEV)
            out[:, UNK], out[:, 5] = 9.0, 1.0
            return out
    assert topk_accuracy(AlwaysUnknownThenFive(), [[4], [4]], torch.tensor([UNK, 5]).numpy(), k=(1,)) == {"top1": 0.5}


def test_the_end_of_a_name_is_not_scored_in_the_search_box():
    import torch

    from src.reviewlens.autocomplete import DEV, EOS, topk_accuracy

    class AlwaysEndThenFive(torch.nn.Module):
        def forward(self, x, lengths):
            out = torch.zeros(len(x), 8, device=DEV)
            out[:, EOS], out[:, 5] = 9.0, 1.0
            return out
    targets = torch.tensor([EOS, 5, 6]).numpy()                  # the first prefix has no next word, so two are scored
    assert topk_accuracy(AlwaysEndThenFive(), [[4], [4], [4]], targets, k=(1,)) == {"top1": 0.5}


def test_temperature_undoes_overconfidence():
    import numpy as np

    from src.reviewlens.explain import calibration, fit_temperature
    rng = np.random.default_rng(0)
    true = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-true))).astype(int)
    t = fit_temperature(3 * true, y)                            # scores three times too strong
    assert abs(t - 3) < 0.15
    ece = [calibration(1 / (1 + np.exp(-3 * true / k)), y)["ece"] for k in (1, t)]
    assert ece[1] < 0.02 < ece[0]
