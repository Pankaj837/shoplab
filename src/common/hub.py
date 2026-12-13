"""Exact versions (commit ids) of everything downloaded from Hugging Face.

Pinning means a later change on the Hub (or a tampered upload) cannot silently change the models or data,
so a re-run uses the same files the reported numbers came from.
"""

REVISIONS = {
    "distilbert-base-uncased": "12040accade4e8a0f71eabdb258fecc2e7e948be",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "fancyzhx/amazon_polarity": "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289",   # dataset
}


def revision(name: str) -> str:
    """Commit id for a Hub repo; fails loudly for a repo that was not pinned."""
    return REVISIONS[name]
