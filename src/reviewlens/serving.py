"""ReviewLens models behind three plain functions (used by the agent and the API). Models load once.

sentiment(text)        DistilBERT if it was trained, otherwise the recurrent model
autocomplete(prefix)   next-word suggestions for the search box
headline(review)       Qwen2.5-0.5B + LoRA if it was trained, otherwise None
Everything runs on the CPU unless REVIEWLENS_DEVICE=cuda, so the GPU stays free for the chat model.
"""
import json
import math
import os
from functools import lru_cache

import numpy as np
import torch

from src.common.paths import MODELS

DEVICE = os.environ.get("REVIEWLENS_DEVICE", "cpu")
BERT_DIR = MODELS / "distilbert_sentiment"
LORA_DIR = MODELS / "qwen_headline_lora"
MAX_CHARS = 4000
TEMPERATURE_FILE = "temperature.json"


@lru_cache(maxsize=1)
def _bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    # BERT_DIR is our own fine-tuned model folder on disk, not a Hub download, so no revision applies
    tok = AutoTokenizer.from_pretrained(BERT_DIR)  # nosec B615
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).float().to(DEVICE).eval()  # nosec B615
    return tok, model


@torch.no_grad()
def margins(texts: list, batch: int = 64) -> list:
    """The model's raw score for many reviews at once: logit(positive) - logit(negative) = the log-odds of "positive".
    Unlike a probability it never rounds to exactly 1, so small differences between two texts stay visible. DistilBERT only."""
    tok, model = _bert()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=128, padding=True, return_tensors="pt").to(DEVICE)
        logits = model(**enc).logits.float()
        out += (logits[:, 1] - logits[:, 0]).tolist()
    return out


@lru_cache(maxsize=1)
def temperature() -> float:
    """The raw scores are over-confident, so they are divided by one number, fitted on the validation reviews (explain.py).
    It never changes an answer, only how sure the model says it is. 1.0 (no change) if it was not fitted."""
    file = BERT_DIR / TEMPERATURE_FILE
    return float(json.loads(file.read_text(encoding="utf-8"))["temperature"]) if file.exists() else 1.0


def confidence(margin: float) -> float:
    """P(positive) from the raw score."""
    return 1 / (1 + math.exp(-margin / temperature()))


def positive_probabilities(texts: list, batch: int = 64) -> list:
    """P(positive) for many reviews at once (DistilBERT only)."""
    return [confidence(m) for m in margins(texts, batch)]


def explain(text: str, max_words: int = 60, method: str = "sampled", samples: int = 300, seed: int = 0) -> dict:
    """Why did the model say that? Which words pushed the answer towards positive (effect > 0) or negative (effect < 0).

    method "leave-one-out": remove each word alone. Simple, but when several words say the same thing (lovely ... delighted)
        removing one changes almost nothing.
    method "sampled" (default): score many random subsets of the words and fit each word's contribution with a small
        linear model (the idea behind LIME), so words that repeat each other still show up.
    Effects are in log-odds of "positive" (the raw model score, which never rounds to exactly 100%). Only the first
    `max_words` words are tested.
    """
    if not BERT_DIR.exists():
        return {"error": "Explanations need the DistilBERT model (run setup/run_reviewlens_deep.sh)."}
    words = text.strip()[:MAX_CHARS].split()[:max_words]
    if not words:
        return {"error": "Empty review."}
    rest = text.strip()[:MAX_CHARS].split()[max_words:]
    if method == "sampled":
        rng = np.random.default_rng(seed)
        keep = rng.random((min(samples, max(80, 10 * len(words))), len(words))) < 0.5
        keep[0] = True                                            # row 0 is the full text
        scores = np.array(margins([" ".join([w for w, k in zip(words, row) if k] + rest) for row in keep]))
        design = np.hstack([keep.astype(float), np.ones((len(keep), 1))])
        penalty = np.eye(design.shape[1]) * 1.0
        penalty[-1, -1] = 0.0                                     # the intercept is not shrunk
        beta = np.linalg.solve(design.T @ design + penalty, design.T @ scores)
        return {"probability_positive": round(confidence(float(scores[0])), 4), "log_odds": round(float(scores[0]), 2),
                "words": [{"word": w, "effect": round(float(b), 3)} for w, b in zip(words, beta[:-1])]}
    variants = [" ".join(words + rest)] + [" ".join(words[:i] + words[i + 1:] + rest) for i in range(len(words))]
    scores = margins(variants)
    return {"probability_positive": round(confidence(scores[0]), 4), "log_odds": round(scores[0], 2),
            "words": [{"word": w, "effect": round(scores[0] - m, 3)} for w, m in zip(words, scores[1:])]}


@lru_cache(maxsize=1)
def _rnn():
    from src.reviewlens.data import UNK
    from src.reviewlens.rnn_models import SentimentRNN
    blob = torch.load(MODELS / "sentiment_rnn.pt", map_location="cpu", weights_only=True)
    model = SentimentRNN(len(blob["vocab"]), **blob["cfg"])
    model.load_state_dict(blob["state"])
    stoi = {w: i for i, w in enumerate(blob["vocab"])}
    return model.to(DEVICE).eval(), stoi, stoi[UNK], blob["max_len"]


@torch.no_grad()
def sentiment(text: str) -> dict:
    text = text.strip()[:MAX_CHARS]
    if not text:
        return {"error": "Empty review."}
    if BERT_DIR.exists():
        p = confidence(margins([text])[0])
        name = "DistilBERT fine-tuned"
    else:
        from src.reviewlens.data import tokenize
        model, stoi, unk, max_len = _rnn()
        ids = [stoi.get(t, unk) for t in tokenize(text)][:max_len] or [unk]
        p = float(torch.sigmoid(model(torch.tensor([ids], device=DEVICE), torch.tensor([len(ids)])))[0])
        name = "recurrent network"
    return {"label": "positive" if p >= 0.5 else "negative", "probability_positive": round(p, 4), "model": name}


@lru_cache(maxsize=1)
def _autocomplete():
    from src.reviewlens.autocomplete import NextWord
    from src.reviewlens.data import Vocab
    blob = torch.load(MODELS / "autocomplete.pt", map_location="cpu", weights_only=True)
    vocab = Vocab.__new__(Vocab)
    vocab.itos = blob["vocab"]
    vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    vocab.pad, vocab.unk, vocab.bos, vocab.eos = 0, 1, 2, 3
    model = NextWord(len(vocab.itos), blob["kind"])
    model.load_state_dict(blob["state"])
    return model.eval(), vocab


@torch.no_grad()
def autocomplete(prefix: str, k: int = 3) -> list:
    model, vocab = _autocomplete()
    ids = [vocab.stoi.get(w, vocab.unk) for w in prefix.lower().split()][-12:]
    if not ids:
        return []
    logits = model(torch.tensor([ids]), torch.tensor([len(ids)]))[0]
    probs = logits.softmax(-1)
    probs[[vocab.pad, vocab.unk, vocab.bos, vocab.eos]] = 0
    return [vocab.itos[i] for i in probs.topk(k).indices.tolist()]


@lru_cache(maxsize=1)
def _headline_model():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.common.hub import revision
    from src.reviewlens.transformer_ft import LLM
    tok = AutoTokenizer.from_pretrained(LLM, revision=revision(LLM))
    base = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.float32 if DEVICE == "cpu" else torch.bfloat16,
                                                revision=revision(LLM))
    return tok, PeftModel.from_pretrained(base, LORA_DIR).to(DEVICE).eval()


@torch.no_grad()
def headline(review: str) -> str | None:
    if not LORA_DIR.exists() or not review.strip():
        return None
    from src.reviewlens.transformer_ft import prompt_for
    tok, model = _headline_model()
    enc = tok(prompt_for(tok, review[:MAX_CHARS]), return_tensors="pt").to(DEVICE)
    ids = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
