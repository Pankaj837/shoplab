"""Step 2.4 - review -> headline with an encoder-decoder, first without and then with attention.

Both models are written here (PyTorch), so every step is visible: encoder, decoder, attention weights,
teacher forcing, greedy decoding. Scored with ROUGE (own implementation).
Run:  setup/py.sh -m src.reviewlens.seq2seq
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.common.paths import MODELS
from src.common.report import save_fig, save_json
from src.reviewlens.data import Vocab, load_sample, pad_batch, tokenize
from src.reviewlens.metrics import rouge_all

SEED = 0
SRC_LEN, TGT_LEN = 60, 12
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRAIN, N_TEST = 40_000, 2_000


class Seq2Seq(nn.Module):
    def __init__(self, src_v, tgt_v, emb=128, hid=256, attention=True, dropout=0.2):
        super().__init__()
        self.attention, self.hid = attention, hid
        self.src_emb = nn.Embedding(src_v, emb, padding_idx=0)
        self.tgt_emb = nn.Embedding(tgt_v, emb, padding_idx=0)
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hid, hid)
        self.dec = nn.GRUCell(emb + 2 * hid, hid)
        self.w_enc = nn.Linear(2 * hid, hid, bias=False)       # attention: score = v . tanh(W_e enc + W_d dec)
        self.w_dec = nn.Linear(hid, hid)
        self.v = nn.Linear(hid, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid + 2 * hid + emb, tgt_v)

    def encode(self, src):
        mask = src != 0
        enc, h = self.enc(self.drop(self.src_emb(src)))
        h0 = torch.tanh(self.bridge(torch.cat([h[0], h[1]], dim=1)))
        # "no attention": the decoder only ever sees one summary vector of the whole review
        pooled = (enc * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return enc, mask, h0, pooled

    def context(self, enc, mask, state, pooled):
        if not self.attention:
            return pooled, None
        scores = self.v(torch.tanh(self.w_enc(enc) + self.w_dec(state).unsqueeze(1))).squeeze(-1)
        weights = scores.masked_fill(~mask, -1e9).softmax(dim=1)
        return (weights.unsqueeze(-1) * enc).sum(1), weights

    def step(self, tok, state, enc, mask, pooled):
        e = self.drop(self.tgt_emb(tok))
        ctx, w = self.context(enc, mask, state, pooled)
        state = self.dec(torch.cat([e, ctx], dim=1), state)
        return self.out(torch.cat([state, ctx, e], dim=1)), state, w

    def forward(self, src, tgt_in):
        enc, mask, state, pooled = self.encode(src)
        logits = []
        for t in range(tgt_in.size(1)):
            lg, state, _ = self.step(tgt_in[:, t], state, enc, mask, pooled)
            logits.append(lg)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def greedy(self, src, tgt_vocab, max_len=TGT_LEN, want_attention=False):
        self.eval()
        enc, mask, state, pooled = self.encode(src)
        tok = torch.full((len(src),), tgt_vocab.bos, device=src.device)
        out, atts = [], []
        banned = torch.zeros(len(src), len(tgt_vocab), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            lg, state, w = self.step(tok, state, enc, mask, pooled)
            lg[:, [tgt_vocab.pad, tgt_vocab.unk, tgt_vocab.bos]] = -1e9
            lg = lg.masked_fill(banned, -1e9)                      # never repeat a word inside one headline
            tok = lg.argmax(dim=1)
            banned[torch.arange(len(src)), tok] = True
            banned[:, tgt_vocab.eos] = False
            out.append(tok)
            if w is not None:
                atts.append(w)
        ids = torch.stack(out, dim=1).cpu().numpy()
        return (ids, torch.stack(atts, dim=1).cpu().numpy()) if want_attention else ids


def make_tensors(rows, sv, tv):
    src = [sv.encode(tokenize(t), SRC_LEN) for t in rows["text"]]
    tgt = [tv.encode(tokenize(t), TGT_LEN, add_bos_eos=True) for t in rows["title"]]
    return src, tgt


def train_model(attention, data, sv, tv, epochs=8):
    torch.manual_seed(SEED)
    model = Seq2Seq(len(sv), len(tv), attention=attention).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    src, tgt = data
    rng = np.random.default_rng(SEED)
    curve = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(src))
        total = n = 0
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            s, _ = pad_batch([src[j] for j in idx], 0)
            t, _ = pad_batch([tgt[j] for j in idx], 0)
            s, t = torch.tensor(s, device=DEV), torch.tensor(t, device=DEV)
            opt.zero_grad()
            logits = model(s, t[:, :-1])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), t[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            n += 1
        curve.append(total / n)
        print(f"  attention={attention} epoch {epoch + 1}: loss {curve[-1]:.3f}")
    return model, curve


def decode_all(model, src_ids, tv):
    out = []
    for i in range(0, len(src_ids), 256):
        s, _ = pad_batch(src_ids[i:i + 256], 0)
        ids = model.greedy(torch.tensor(s, device=DEV), tv)
        out += [tv.decode(row).split() for row in ids]
    return out


def main():
    df = load_sample()
    train = df[df["split"] == "train"].head(N_TRAIN)
    test = df[df["split"] == "test"].head(N_TEST).reset_index(drop=True)
    sv = Vocab([tokenize(t) for t in train["text"]], max_size=15000, min_freq=3)
    tv = Vocab([tokenize(t) for t in train["title"]], max_size=8000, min_freq=3)
    data = make_tensors(train, sv, tv)
    test_src, _ = make_tensors(test, sv, tv)
    refs = [tokenize(t) for t in test["title"]]
    out = {"n_train": len(train), "n_test": len(test), "src_vocab": len(sv), "tgt_vocab": len(tv)}

    results, curves, preds = [], {}, {}
    for attention in (False, True):
        name = "encoder-decoder + attention" if attention else "encoder-decoder (no attention)"
        t0 = time.time()
        model, curve = train_model(attention, data, sv, tv)
        secs = time.time() - t0
        p = decode_all(model, test_src, tv)
        preds[name] = p
        results.append({"model": name, **rouge_all(p, refs), "train_seconds": round(secs, 1),
                        "parameters": int(sum(x.numel() for x in model.parameters()))})
        curves[name] = curve
        print(results[-1])
        if attention:
            att_model = model

    # simple baselines
    first_words = [tokenize(t)[:5] for t in test["text"]]
    results.append({"model": "baseline: first 5 words of the review", **rouge_all(first_words, refs)})
    results.append({"model": "baseline: always 'great product'", **rouge_all([["great", "product"]] * len(refs), refs)})
    out["results"] = results

    # attention picture for one review
    k = 3
    s, _ = pad_batch([test_src[k]], 0)
    ids, att = att_model.greedy(torch.tensor(s, device=DEV), tv, want_attention=True)
    words = tokenize(test["text"][k])[:SRC_LEN]
    out_words = tv.decode(ids[0]).split()
    mat = att[0][:len(out_words), :len(words)]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.imshow(mat, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(words)), words, rotation=90, fontsize=6)
    ax.set_yticks(range(len(out_words)), out_words, fontsize=8)
    ax.grid(False)
    ax.set_title("Attention: which review words the decoder looked at for each headline word")
    save_fig("reviewlens", "attention_map", fig)

    out["examples"] = [{"review": test["text"][i][:300], "true_title": test["title"][i],
                        "no_attention": " ".join(preds["encoder-decoder (no attention)"][i]),
                        "with_attention": " ".join(preds["encoder-decoder + attention"][i])} for i in range(8)]
    out["predictions_first_300"] = {name: [" ".join(p) for p in preds[name][:300]] for name in preds}
    out["references_first_300"] = [" ".join(r) for r in refs[:300]]
    out["loss_curves"] = curves
    torch.save({"state": att_model.state_dict(), "src_vocab": sv.itos, "tgt_vocab": tv.itos}, MODELS / "seq2seq_attention.pt")
    save_json("reviewlens", "seq2seq", out)


if __name__ == "__main__":
    main()
