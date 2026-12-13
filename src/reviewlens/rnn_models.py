"""Step 2.2 - sentiment with recurrent networks: simple RNN, LSTM, GRU, bidirectional LSTM.

One shared training loop, so the only difference between rows of the table is the cell.
Run:  setup/py.sh -m src.reviewlens.rnn_models
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.common.paths import MODELS
from src.common.report import save_fig, save_json
from src.reviewlens.data import Vocab, load_sample, pad_batch, tokenize

MAX_LEN = 100
SEED = 0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, kind="lstm", emb=100, hidden=128, bidirectional=False, dropout=0.3, pretrained=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        if pretrained is not None:
            self.emb.weight.data.copy_(torch.tensor(pretrained))
        cell = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = cell(emb, hidden, batch_first=True, bidirectional=bidirectional)
        self.kind, self.bidir = kind, bidirectional
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.drop(self.emb(x)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if self.kind == "lstm" else h              # LSTM returns (h, c)
        last = torch.cat([h[-2], h[-1]], dim=1) if self.bidir else h[-1]
        return self.out(self.drop(last)).squeeze(1)


def batches(ids, y, vocab, size, shuffle, rng=None):
    order = rng.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        x, lengths = pad_batch([ids[j] for j in idx], vocab.pad, MAX_LEN)
        yield (torch.tensor(x, device=DEV), torch.tensor(lengths, device=DEV),
               torch.tensor(y[idx], dtype=torch.float32, device=DEV))


@torch.no_grad()
def predict(model, ids, y, vocab):
    model.eval()
    out = [model(x, l).cpu().numpy() for x, l, _ in batches(ids, y, vocab, 512, False)]
    return np.concatenate(out)


def fit(model, data, vocab, epochs=6, lr=2e-3):
    (tr_ids, y_tr), (va_ids, y_va) = data["train"], data["val"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    best, state, curve = 0.0, None, []
    for _ in range(epochs):
        model.train()
        for x, l, y in batches(tr_ids, y_tr, vocab, 128, True, rng):
            opt.zero_grad()
            loss_fn(model(x, l), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # stops exploding gradients in RNNs
            opt.step()
        acc = accuracy_score(y_va, predict(model, va_ids, y_va, vocab) > 0)
        curve.append(float(acc))
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return curve


def main():
    torch.manual_seed(SEED)
    df = load_sample()
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    toks = {k: [tokenize(t) for t in d["text"]] for k, d in (("train", tr), ("val", va), ("test", te))}
    vocab = Vocab(toks["train"], max_size=20000, min_freq=3)
    data = {k: ([vocab.encode(t, MAX_LEN) for t in toks[k]], d["label"].values) for k, d in (("train", tr), ("val", va), ("test", te))}

    w2v = Word2Vec(toks["train"], vector_size=100, window=5, min_count=3, workers=1, epochs=5, seed=SEED)   # one thread: repeatable
    pretrained = np.random.default_rng(SEED).normal(0, 0.1, (len(vocab), 100)).astype(np.float32)
    pretrained[0] = 0
    for w, i in vocab.stoi.items():
        if w in w2v.wv:
            pretrained[i] = w2v.wv[w]

    configs = [
        ("simple RNN", dict(kind="rnn")),
        ("LSTM", dict(kind="lstm")),
        ("GRU", dict(kind="gru")),
        ("bidirectional LSTM", dict(kind="lstm", bidirectional=True)),
        ("bidirectional LSTM + word2vec start", dict(kind="lstm", bidirectional=True, pretrained=pretrained)),
    ]
    rows, curves, best_model, best_val = [], {}, None, 0
    for name, cfg in configs:
        torch.manual_seed(SEED)
        model = SentimentRNN(len(vocab), **cfg).to(DEV)
        t0 = time.time()
        curve = fit(model, data, vocab)
        secs = time.time() - t0
        logit = predict(model, *data["test"], vocab)
        y = data["test"][1]
        row = {"model": name, "accuracy": float(accuracy_score(y, logit > 0)), "f1": float(f1_score(y, logit > 0)),
               "roc_auc": float(roc_auc_score(y, logit)), "train_seconds": round(secs, 1),
               "parameters": int(sum(p.numel() for p in model.parameters())), "val_accuracy_by_epoch": curve}
        rows.append(row)
        curves[name] = curve
        print({k: v for k, v in row.items() if k != "val_accuracy_by_epoch"})
        if max(curve) > best_val:                    # chosen on validation, never on the test reviews
            best_val, best_model, best_name, best_cfg = max(curve), model, name, cfg
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, c in curves.items():
        ax.plot(range(1, len(c) + 1), c, marker="o", label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Recurrent models on review sentiment")
    ax.legend(fontsize=8)
    save_fig("reviewlens", "rnn_curves", fig)

    cfg = {k: v for k, v in best_cfg.items() if k != "pretrained"}
    torch.save({"state": best_model.state_dict(), "cfg": cfg, "vocab": vocab.itos, "max_len": MAX_LEN}, MODELS / "sentiment_rnn.pt")
    save_json("reviewlens", "rnn_models", {"results": rows, "best": best_name, "chosen_on": "validation accuracy", "max_len": MAX_LEN,
                                           "n": {"train": len(tr), "val": len(va), "test": len(te)}})


if __name__ == "__main__":
    main()
