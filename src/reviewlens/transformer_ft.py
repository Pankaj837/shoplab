"""Step 2.5 - pretrained transformers: fine-tune DistilBERT for sentiment, and LoRA-tune Qwen2.5-0.5B to write headlines.

Downloads (from Hugging Face, Apache-2.0): distilbert-base-uncased (~270 MB), Qwen/Qwen2.5-0.5B-Instruct (~1 GB).
Run:  setup/py.sh -m src.reviewlens.transformer_ft [sentiment|headlines|score-headlines]
"""
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.common.hub import revision
from src.common.paths import MODELS
from src.common.report import load_json, save_json
from src.reviewlens.data import load_sample, tokenize
from src.reviewlens.metrics import rouge_all

SEED = 0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BERT = "distilbert-base-uncased"
LLM = "Qwen/Qwen2.5-0.5B-Instruct"


def finetune_sentiment(n_train=None, epochs=2, max_len=128, batch=32, lr=3e-5):
    torch.manual_seed(SEED)
    df = load_sample()
    tr = df[df["split"] == "train"]
    tr = tr if n_train is None else tr.head(n_train)          # None = every training review
    te = df[df["split"] == "test"]
    tok = AutoTokenizer.from_pretrained(BERT, revision=revision(BERT))
    model = AutoModelForSequenceClassification.from_pretrained(BERT, num_labels=2, revision=revision(BERT)).to(DEV)
    steps = epochs * int(np.ceil(len(tr) / batch))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    losses = []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        for i in range(0, len(order), batch):
            rows = tr.iloc[order[i:i + batch]]
            enc = tok(list(rows["text"]), truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc, labels=torch.tensor(rows["label"].values, device=DEV)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
            if len(losses) % 100 == 0:
                print(f"  step {len(losses)}/{steps} loss {np.mean(losses[-100:]):.3f}")
    train_secs = time.time() - t0

    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(te), 128):
            enc = tok(list(te["text"].iloc[i:i + 128]), truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits.append(model(**enc).logits.float().cpu().numpy())
    logits = np.concatenate(logits)
    y = te["label"].values
    margin = logits[:, 1] - logits[:, 0]
    # speed: one review at a time, as an API would see it
    one = tok(te["text"].iloc[0], truncation=True, max_length=max_len, return_tensors="pt").to(DEV)
    times = []
    with torch.no_grad():
        for _ in range(60):
            torch.cuda.synchronize(); a = time.time(); model(**one); torch.cuda.synchronize(); times.append(time.time() - a)
    result = {"model": "DistilBERT fine-tuned", "accuracy": float(accuracy_score(y, margin > 0)), "f1": float(f1_score(y, margin > 0)),
              "roc_auc": float(roc_auc_score(y, margin)), "train_seconds": round(train_secs, 1), "train_reviews": len(tr),
              "epochs": epochs, "parameters": int(sum(p.numel() for p in model.parameters())),
              "latency_ms_one_review_gpu": round(1000 * float(np.median(times[10:])), 1)}
    print(result)
    model.save_pretrained(MODELS / "distilbert_sentiment")
    tok.save_pretrained(MODELS / "distilbert_sentiment")
    return result


def prompt_for(tok, review):
    words = review.split()
    short = " ".join(words[:120])
    msgs = [{"role": "user", "content": f"Write a short headline for this product review.\n\nReview: {short}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, reviews, batch=16, max_new_tokens=16):
    tok.padding_side = "left"
    outs = []
    model.eval()
    for i in range(0, len(reviews), batch):
        enc = tok([prompt_for(tok, r) for r in reviews[i:i + batch]], return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0] for row in ids]
    return outs


def headline_loss(model, ids, att, lab):
    """The usual next-word loss, but word scores are computed only at the headline positions. Scoring the whole prompt
    (151,936 scores per word) needs over 1 GB more per batch, which overflows a 6 GB graphics card."""
    keep = (lab[:, 1:] != -100).any(dim=0).nonzero().squeeze(1)          # positions whose next word is part of a headline
    logits = model(input_ids=ids, attention_mask=att, logits_to_keep=keep).logits
    return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), lab[:, keep + 1].flatten(), ignore_index=-100)


def lora_headlines(n_train=5000, batch=8, accum=2, lr=2e-4, max_prompt_words=120):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(SEED)
    df = load_sample()
    tr = df[df["split"] == "train"].head(n_train).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(LLM, revision=revision(LLM))
    model = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, revision=revision(LLM)).to(DEV)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps = int(np.ceil(len(tr) / batch / accum))
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)

    def encode(row):
        p = tok(prompt_for(tok, row["text"]), add_special_tokens=False)["input_ids"]
        t = tok(row["title"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        return p + t, [-100] * len(p) + t                              # loss only on the headline

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(tr))
    model.train()
    t0, losses = time.time(), []
    for b, i in enumerate(range(0, len(order), batch)):
        pairs = [encode(tr.iloc[j]) for j in order[i:i + batch]]
        n = max(len(x) for x, _ in pairs)
        ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x, _ in pairs], device=DEV)
        lab = torch.tensor([y + [-100] * (n - len(y)) for _, y in pairs], device=DEV)
        att = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in pairs], device=DEV)
        loss = headline_loss(model, ids, att, lab)
        (loss / accum).backward()
        losses.append(loss.item())
        if (b + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if (b + 1) % 50 == 0:
            print(f"  batch {b + 1} loss {np.mean(losses[-50:]):.3f}")
    train_secs = time.time() - t0
    model.save_pretrained(MODELS / "qwen_headline_lora")
    return score_headlines({"train_seconds": round(train_secs, 1), "trainable_parameters": trainable, "total_parameters": total,
                            "train_reviews": len(tr)})


def paired_gain(a, b, refs, n_boot=2000):
    """Mean of (ROUGE of a - ROUGE of b) per review, with a 95% range from resampling the reviews."""
    rng = np.random.default_rng(SEED)
    each = [[rouge_all([p], [r]) for p, r in zip(preds, refs)] for preds in (a, b)]
    out = {}
    for m in ("rouge1", "rouge2", "rougeL"):
        d = np.array([x[m] - y[m] for x, y in zip(*each)])
        lo, hi = np.percentile(rng.choice(d, (n_boot, len(d))).mean(axis=1), [2.5, 97.5])
        out[m] = {"mean": float(d.mean()), "low": float(lo), "high": float(hi)}
    return out


def score_headlines(training: dict):
    """Untrained and LoRA-tuned model on the same test reviews that seq2seq.py scores."""
    from peft import PeftModel

    from src.reviewlens.seq2seq import N_TEST
    df = load_sample()
    te = df[df["split"] == "test"].head(N_TEST).reset_index(drop=True)
    refs = [tokenize(t) for t in te["title"]]
    tok = AutoTokenizer.from_pretrained(LLM, revision=revision(LLM))
    model = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, revision=revision(LLM)).to(DEV)
    base_out = generate(model, tok, list(te["text"]), batch=64)
    model = PeftModel.from_pretrained(model, MODELS / "qwen_headline_lora").to(DEV)
    tuned_out = generate(model, tok, list(te["text"]), batch=64)
    base_tok, tuned_tok = [tokenize(t) for t in base_out], [tokenize(t) for t in tuned_out]
    base_scores, tuned_scores = rouge_all(base_tok, refs), rouge_all(tuned_tok, refs)
    print("untrained:", base_scores, "tuned:", tuned_scores)
    s2s = {r["model"]: {k: r[k] for k in ("rouge1", "rouge2", "rougeL")}
           for r in load_json("reviewlens", "seq2seq")["results"] if r["model"].startswith("encoder-decoder")}
    result = {"results": [
        {"model": "Qwen2.5-0.5B-Instruct, no training", **base_scores},
        {"model": "Qwen2.5-0.5B-Instruct + LoRA", **tuned_scores, "train_seconds": training["train_seconds"]},
        *[{"model": f"from-scratch {k}", **v} for k, v in s2s.items()]],
        **training, "test_reviews": len(te), "lora_minus_untrained": paired_gain(tuned_tok, base_tok, refs),
        "examples": [{"review": te["text"][i][:250], "true_title": te["title"][i], "base": base_out[i], "lora": tuned_out[i]} for i in range(8)]}
    return result


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "sentiment"):
        save_json("reviewlens", "transformer_sentiment", finetune_sentiment())
    if which in ("all", "headlines"):
        save_json("reviewlens", "lora_headlines", lora_headlines())
    if which == "score-headlines":                                     # score the saved model again, no training
        old = load_json("reviewlens", "lora_headlines")
        training = {k: old[k] for k in ("trainable_parameters", "total_parameters", "train_reviews")}
        training["train_seconds"] = old.get("train_seconds") or old["results"][1]["train_seconds"]
        save_json("reviewlens", "lora_headlines", score_headlines(training))
