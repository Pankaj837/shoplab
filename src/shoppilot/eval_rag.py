"""Scores every search method on the written question set (3-shoppilot/qa_policy.json).

hit@1 / hit@3 : the right page is first / in the top three
MRR           : mean of 1/(position of the right page)
fact@3        : the words that answer the question are really inside the three chunks returned
Run:  setup/py.sh -m src.shoppilot.eval_rag            (no language model needed)
      setup/py.sh -m src.shoppilot.eval_rag llm        (adds the LLM-guided vectorless method, needs Ollama)
"""
import json
import sys
import time

from src.common.paths import ROOT
from src.common.report import save_json
from src.shoppilot import rag

QA = ROOT / "3-shoppilot" / "qa_policy.json"


def score(searcher, questions, k=3) -> dict:
    hit1 = hit3 = mrr = fact = 0.0
    misses = []
    t0 = time.time()
    for q in questions:
        docs = searcher.search(q["question"], k)
        pages = [d.metadata["doc"] for d in docs]
        text = " ".join(d.page_content for d in docs).lower()
        rank = pages.index(q["doc"]) + 1 if q["doc"] in pages else 0
        hit1 += rank == 1
        hit3 += rank > 0
        mrr += 1 / rank if rank else 0
        ok = all(m in text for m in q["must_contain"])
        fact += ok
        if not ok:
            misses.append(q["id"])
    n = len(questions)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": mrr / n, "fact@3": fact / n,
            "ms_per_question": round(1000 * (time.time() - t0) / n, 1), "missed_ids": misses}


def main():
    questions = json.loads(QA.read_text(encoding="utf-8"))
    docs = rag.load_docs()
    chunks = rag.split_by_section(docs)
    vector, keyword = rag.VectorSearch(chunks), rag.KeywordSearch(chunks)
    hybrid = rag.HybridSearch(chunks, vector, keyword)
    methods = {
        "keyword (BM25)": keyword,
        "vector (Chroma)": vector,
        "vector (FAISS)": rag.FaissSearch(chunks),
        "hybrid (BM25 + vector)": hybrid,
        "hybrid + cross-encoder rerank": rag.RerankSearch(chunks, hybrid),
        "vectorless (tree, word match)": rag.VectorlessSearch(chunks),
        "graph (Kuzu, Cypher)": rag.GraphSearch(chunks),
        "vector, fixed-size chunks": rag.VectorSearch(rag.split_fixed(docs)),
    }
    if "llm" in sys.argv:
        from src.shoppilot.llm import get_model
        methods["vectorless (LLM reads contents)"] = rag.VectorlessSearch(chunks, llm=get_model())
    results = {}
    for name, searcher in methods.items():
        results[name] = score(searcher, questions)
        r = results[name]
        print(f"{name:34s} hit@1 {r['hit@1']:.3f}  hit@3 {r['hit@3']:.3f}  mrr {r['mrr']:.3f}  fact@3 {r['fact@3']:.3f}  {r['ms_per_question']} ms")
    save_json("shoppilot", "rag_eval", {"questions": len(questions), "chunks": len(chunks), "results": results})


if __name__ == "__main__":
    main()
