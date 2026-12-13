"""Step 2.1 - classic text methods: bag-of-words, TF-IDF, word2vec, and a first small neural network.

All are scored on the same 6,000 held-out reviews. Run:  setup/py.sh -m src.reviewlens.text_baselines
"""
import time

import numpy as np
import torch
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from torch import nn

from src.common.report import save_json
from src.reviewlens.data import Vocab, load_sample, pad_batch, tokenize

SEED = 0


def score(name, y, pred, proba, secs, extra=None):
    return {"model": name, "accuracy": float(accuracy_score(y, pred)), "f1": float(f1_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, proba)), "train_seconds": round(secs, 1), **(extra or {})}


def avg_vectors(w2v, token_lists):
    dim = w2v.vector_size
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        vecs = [w2v.wv[t] for t in toks if t in w2v.wv]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return out


class EmbeddingBagNet(nn.Module):
    """The simplest neural text model: look up a vector per word, average them, one linear layer."""

    def __init__(self, vocab_size, dim=64):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean", padding_idx=0)
        self.out = nn.Linear(dim, 1)

    def forward(self, x):
        return self.out(self.emb(x)).squeeze(1)


def train_bag_net(vocab, train_ids, y_train, val_ids, y_val, test_ids, epochs=8):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    net = EmbeddingBagNet(len(vocab)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr, _ = pad_batch(train_ids, vocab.pad, 120)
    Xva, _ = pad_batch(val_ids, vocab.pad, 120)
    Xte, _ = pad_batch(test_ids, vocab.pad, 120)
    Xtr, ytr = torch.tensor(Xtr, device=dev), torch.tensor(y_train, dtype=torch.float32, device=dev)
    best, state = 0, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = ((net(torch.tensor(Xva, device=dev)) > 0).cpu().numpy() == y_val).mean()
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        logit = net(torch.tensor(Xte, device=dev)).cpu().numpy()
    return logit


def main():
    df = load_sample()
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values
    rows = []

    t0 = time.time()
    bow = CountVectorizer(max_features=30000, ngram_range=(1, 1), min_df=3).fit(tr["text"])
    Xtr, Xte = bow.transform(tr["text"]), bow.transform(te["text"])
    nb = MultinomialNB().fit(Xtr, y_tr)
    rows.append(score("bag-of-words + naive Bayes", y_te, nb.predict(Xte), nb.predict_proba(Xte)[:, 1], time.time() - t0))
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, C=0.5).fit(Xtr, y_tr)
    rows.append(score("bag-of-words + logistic regression", y_te, lr.predict(Xte), lr.predict_proba(Xte)[:, 1], time.time() - t0))

    t0 = time.time()
    tfidf = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(tr["text"])
    Ttr, Tte = tfidf.transform(tr["text"]), tfidf.transform(te["text"])
    lr2 = LogisticRegression(max_iter=1000, C=4).fit(Ttr, y_tr)
    rows.append(score("TF-IDF (1-2 words) + logistic regression", y_te, lr2.predict(Tte), lr2.predict_proba(Tte)[:, 1], time.time() - t0))
    t0 = time.time()
    svm = LinearSVC(C=0.5).fit(Ttr, y_tr)
    rows.append(score("TF-IDF (1-2 words) + linear SVM", y_te, svm.predict(Tte), svm.decision_function(Tte), time.time() - t0))

    toks_tr = [tokenize(t) for t in tr["text"]]
    toks_te = [tokenize(t) for t in te["text"]]
    toks_va = [tokenize(t) for t in va["text"]]
    t0 = time.time()
    w2v = Word2Vec(toks_tr, vector_size=100, window=5, min_count=3, workers=1, epochs=5, seed=SEED)   # one thread: repeatable
    w2v_secs = time.time() - t0
    lr3 = LogisticRegression(max_iter=2000).fit(avg_vectors(w2v, toks_tr), y_tr)
    Wte = avg_vectors(w2v, toks_te)
    rows.append(score("word2vec average + logistic regression", y_te, lr3.predict(Wte), lr3.predict_proba(Wte)[:, 1], time.time() - t0))
    similar = {w: [x for x, _ in w2v.wv.most_similar(w, topn=5)] for w in ("great", "terrible", "battery", "refund") if w in w2v.wv}

    vocab = Vocab(toks_tr, max_size=20000, min_freq=3)
    t0 = time.time()
    logit = train_bag_net(vocab, [vocab.encode(t) for t in toks_tr], y_tr, [vocab.encode(t) for t in toks_va], y_va,
                          [vocab.encode(t) for t in toks_te])
    rows.append(score("embedding-bag neural net (PyTorch)", y_te, (logit > 0).astype(int), logit, time.time() - t0))

    for r in rows:
        print(r)
    save_json("reviewlens", "text_baselines", {"results": rows, "word2vec_neighbours": similar, "word2vec_train_seconds": round(w2v_secs, 1),
                                               "n": {"train": len(tr), "val": len(va), "test": len(te)}})


if __name__ == "__main__":
    main()
