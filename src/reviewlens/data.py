"""Review data for ReviewLens: a balanced 60,000-review sample of Amazon Review Polarity.

Source: https://huggingface.co/datasets/fancyzhx/amazon_polarity (Apache-2.0), test split file.
These are product reviews from Amazon, NOT reviews of the gift shop in StoreBrain. The README says so.
"""
import re
import shutil
from collections import Counter

import numpy as np
import pandas as pd

from src.common.paths import PROCESSED, RAW

RAW_FILE = RAW / "amazon_polarity_test.parquet"
SAMPLE = PROCESSED / "reviews_sample.parquet"
SEED = 0
N_TOTAL = 60_000
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?.,]")


def tokenize(text: str):
    return _TOKEN.findall(str(text).lower())


def download_raw():
    """Fetches the one file we sample from (about 117 MB, huggingface.co, free, no account)."""
    from huggingface_hub import hf_hub_download

    from src.common.hub import revision
    print("downloading Amazon Review Polarity test file (about 117 MB)")
    got = hf_hub_download("fancyzhx/amazon_polarity", "amazon_polarity/test-00000-of-00001.parquet", repo_type="dataset",
                          revision=revision("fancyzhx/amazon_polarity"))
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(got, RAW_FILE)


def make_sample():
    if not RAW_FILE.exists():
        download_raw()
    df = pd.read_parquet(RAW_FILE)
    df = df.dropna(subset=["title", "content"])
    df = df[(df["title"].str.len() > 3) & (df["content"].str.len() > 20)]
    per_class = N_TOTAL // 2
    parts = [df[df["label"] == c].sample(per_class, random_state=SEED) for c in (0, 1)]
    df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_val = n_test = 6000
    split = np.array(["train"] * len(df), dtype=object)
    split[:n_val] = "val"
    split[n_val:n_val + n_test] = "test"
    df["split"] = split
    df = df.rename(columns={"content": "text"})[["label", "title", "text", "split"]]
    df.to_parquet(SAMPLE, index=False)
    return df


def load_sample() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE) if SAMPLE.exists() else make_sample()


class Vocab:
    def __init__(self, token_lists, max_size=20_000, min_freq=3, specials=(PAD, UNK, BOS, EOS)):
        counts = Counter(t for toks in token_lists for t in toks)
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = list(specials) + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.unk, self.bos, self.eos = (self.stoi[s] for s in specials)

    def __len__(self):
        return len(self.itos)

    def encode(self, toks, max_len=None, add_bos_eos=False):
        ids = [self.stoi.get(t, self.unk) for t in toks]
        if max_len:
            ids = ids[: max_len - (2 if add_bos_eos else 0)]
        return [self.bos, *ids, self.eos] if add_bos_eos else ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i not in (self.pad, self.bos):
                out.append(self.itos[i])
        return " ".join(out)


def pad_batch(seqs, pad_id, max_len=None):
    n = max(len(s) for s in seqs) if max_len is None else max_len
    arr = np.full((len(seqs), n), pad_id, dtype=np.int64)
    lengths = np.zeros(len(seqs), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[:n]
        arr[i, :len(s)] = s
        lengths[i] = max(1, len(s))
    return arr, lengths
