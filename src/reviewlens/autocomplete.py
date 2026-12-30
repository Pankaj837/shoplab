"""Step 2.3 - search box autocomplete: predict the next word of a product name with an LSTM and a GRU.

Trained on the shop's own 4,700 product names. Compared with a simple bigram count table.
Run:  setup/py.sh -m src.reviewlens.autocomplete
"""
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.common.paths import MODELS
from src.common.report import save_json
from src.reviewlens.data import Vocab
from src.storebrain.data import connect

SEED = 0
PAD, UNK, BOS, EOS = 0, 1, 2, 3                             # vocabulary slots that are not words (see data.Vocab)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_names():
    with connect() as con:
        names = pd.read_sql("SELECT description FROM products", con)["description"].tolist()
    return [n.lower().split() for n in names if len(n.split()) >= 2]


def samples(names, vocab):
    """Every prefix of every name -> the next word (EOS after the last word)."""
    prefixes, targets = [], []
    for words in names:
        ids = vocab.encode(words)
        for k in range(1, len(ids) + 1):
            prefixes.append(ids[:k])
            targets.append(ids[k] if k < len(ids) else vocab.eos)
    return prefixes, np.array(targets)


class NextWord(nn.Module):
    def __init__(self, vocab_size, kind="lstm", emb=64, hidden=128, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x, lengths):
        o, _ = self.rnn(self.drop(self.emb(x)))
        last = o[torch.arange(len(x)), lengths - 1]            # state after the last real word
        return self.out(self.drop(last))


def tensorise(prefixes, pad):
    n = max(len(p) for p in prefixes)
    x = np.full((len(prefixes), n), pad, dtype=np.int64)
    lengths = np.array([len(p) for p in prefixes])
    for i, p in enumerate(prefixes):
        x[i, :len(p)] = p
    return torch.tensor(x, device=DEV), torch.tensor(lengths, device=DEV)


def with_next_word(prefixes, targets):
    """Only the prefixes that are followed by another word."""
    keep = np.flatnonzero(targets != EOS)
    return [prefixes[i] for i in keep], targets[keep]


@torch.no_grad()
def topk_accuracy(model, prefixes, targets, k=(1, 3)):
    """Share of prefixes whose real next word is in the top k, for prefixes that have one. The search box shows words only,
    so "the name ends here" is neither suggested nor scored, and a next word outside the vocabulary is always a miss."""
    model.eval()
    prefixes, targets = with_next_word(prefixes, targets)
    hits = {i: 0 for i in k}
    for s in range(0, len(prefixes), 1024):
        x, l = tensorise(prefixes[s:s + 1024], 0)
        logits = model(x, l)
        logits[:, [PAD, UNK, BOS, EOS]] = -float("inf")
        top = logits.topk(max(k), dim=1).indices.cpu().numpy()
        tgt = targets[s:s + 1024]
        for i in k:
            hits[i] += int((top[:, :i] == tgt[:, None]).any(axis=1).sum())
    return {f"top{i}": hits[i] / len(prefixes) for i in k}


def train(kind, vocab, tr, epochs=40):
    torch.manual_seed(SEED)
    model = NextWord(len(vocab), kind).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(tr[0]))
        for i in range(0, len(order), 256):
            idx = order[i:i + 256]
            x, l = tensorise([tr[0][j] for j in idx], 0)
            opt.zero_grad()
            loss_fn(model(x, l), torch.tensor(tr[1][idx], device=DEV)).backward()
            opt.step()
    return model


@torch.no_grad()
def complete(model, vocab, text, k=3):
    """Top k next-word suggestions for what has been typed so far."""
    ids = vocab.encode(text.lower().split())
    if not ids:
        return []
    x, l = tensorise([ids], 0)
    model.eval()
    probs = model(x, l).softmax(dim=-1)[0]
    probs[[vocab.pad, vocab.unk, vocab.bos, vocab.eos]] = 0
    return [vocab.itos[i] for i in probs.topk(k).indices.tolist()]


def main():
    names = load_names()
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(names))
    cut = int(0.9 * len(names))
    train_names, test_names = [names[i] for i in order[:cut]], [names[i] for i in order[cut:]]
    n_val = len(test_names)                                   # held out of training, to choose LSTM or GRU
    train_names, val_names = train_names[:-n_val], train_names[-n_val:]
    vocab = Vocab(train_names, max_size=8000, min_freq=2)
    tr, va, te = samples(train_names, vocab), samples(val_names, vocab), samples(test_names, vocab)
    print("names", len(names), "vocab", len(vocab), "train / val / test prefixes", len(tr[0]), len(va[0]), len(te[0]))

    # baselines: most common next word after the last word (bigram), and the most common word overall
    nxt = defaultdict(Counter)
    for p, t in zip(*tr):
        nxt[p[-1]][t] += 1
    overall = Counter(tr[1]).most_common(5)

    def base_topk(prefixes, targets, k):
        hits = 0
        prefixes, targets = with_next_word(prefixes, targets)
        for p, t in zip(prefixes, targets):
            top = [w for w, _ in (nxt[p[-1]].most_common() if p[-1] in nxt else overall) if w not in (UNK, EOS)][:k]
            hits += t in top
        return hits / len(prefixes)
    rows = [{"model": "bigram counts (last word only)", "top1": base_topk(*te, 1), "top3": base_topk(*te, 3), "train_seconds": 0}]
    models = {}
    for kind in ("lstm", "gru"):
        t0 = time.time()
        m = train(kind, vocab, tr)
        models[kind] = m
        rows.append({"model": kind.upper() + " (reads the whole prefix)", **topk_accuracy(m, *te),
                     "val_top3": topk_accuracy(m, *va)["top3"], "train_seconds": round(time.time() - t0, 1)})
    print(rows)
    best = max(("lstm", "gru"), key=lambda k: topk_accuracy(models[k], *va)["top3"])
    demo = {q: complete(models[best], vocab, q) for q in ("red", "white hanging", "set of 6", "vintage", "heart", "paper")}
    print(demo)
    torch.save({"state": models[best].state_dict(), "kind": best, "vocab": vocab.itos}, MODELS / "autocomplete.pt")
    save_json("reviewlens", "autocomplete", {"results": rows, "best": best, "examples": demo,
                                             "n_names": len(names), "vocab": len(vocab),
                                             "test_prefixes": len(with_next_word(*te)[0]), "chosen_on": "validation names",
                                             "note": "Names are split by product, but many names are variants of each other (colours, sizes), which makes the task easier."})


if __name__ == "__main__":
    main()
