"""Step 3.2 - answering from the shop's documents, with six different ways of finding the right text.

  vector      meaning search: sentence embeddings in Chroma
  faiss       the same embeddings in a FAISS index
  keyword     BM25 word matching (no neural network)
  hybrid      keyword + vector merged with reciprocal rank fusion
  rerank      hybrid candidates re-ordered by a cross-encoder that reads question and text together
  vectorless  no embeddings: walk the table of contents (document -> section), like a person would
  graph       a Kuzu graph database (Section)-[:MENTIONS]->(Term), queried with Cypher

Every searcher has .search(question, k) -> list of LangChain Documents (metadata: doc, section, id).
"""
import math
import re
import shutil
import uuid
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from src.common.hub import revision
from src.common.paths import PROCESSED, ROOT

KNOWLEDGE = ROOT / "3-shoppilot" / "knowledge"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"      # ~90 MB
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"       # ~90 MB
STOP = set("a an and are as at be but by can do does for from has have how i if in is it its me my no not of on or our should "
           "so that the their them then there they this to us was we what when where which who will with would you your".split())


# ---------------------------------------------------------------- loading and splitting
def load_docs() -> list[Document]:
    return [Document(page_content=p.read_text(encoding="utf-8"), metadata={"doc": p.stem}) for p in sorted(KNOWLEDGE.glob("*.md"))]


def split_by_section(docs: list[Document]) -> list[Document]:
    """One chunk per '##' section; the document title stays in the text so a chunk makes sense alone."""
    splitter = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
    out = []
    for d in docs:
        for part in splitter.split_text(d.page_content):
            if "section" not in part.metadata:
                continue
            title, section = part.metadata.get("title", d.metadata["doc"]), part.metadata["section"]
            out.append(Document(page_content=f"{title} - {section}\n{part.page_content}",
                                metadata={"doc": d.metadata["doc"], "title": title, "section": section, "id": len(out)}))
    return out


def split_fixed(docs: list[Document], size: int = 400, overlap: int = 60) -> list[Document]:
    parts = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_documents(docs)
    for i, p in enumerate(parts):
        p.metadata.update({"id": i, "section": ""})
    return parts


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOP]


@lru_cache(maxsize=1)
def embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu", "revision": revision(EMBED_MODEL)}, encode_kwargs={"normalize_embeddings": True})


# ---------------------------------------------------------------- searchers
class VectorSearch:
    def __init__(self, chunks):
        from langchain_chroma import Chroma
        self.chunks = chunks
        name = f"kb_{uuid.uuid4().hex}"          # never reused: the same name would add the same chunks a second time
        self.store = Chroma.from_documents(chunks, embeddings(), collection_name=name)

    def search(self, question, k=3):
        return self.store.similarity_search(question, k=k)


class FaissSearch:
    def __init__(self, chunks):
        from langchain_community.vectorstores import FAISS
        self.store = FAISS.from_documents(chunks, embeddings())

    def search(self, question, k=3):
        return self.store.similarity_search(question, k=k)


class KeywordSearch:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokens(c.page_content) for c in chunks])

    def search(self, question, k=3):
        scores = self.bm25.get_scores(tokens(question))
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in order]


def reciprocal_rank_fusion(rankings: list[list[Document]], k: int, c: int = 60) -> list[Document]:
    """Each list votes 1/(c + rank) for a chunk; chunks liked by several lists rise to the top."""
    score, keep = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            i = doc.metadata["id"]
            score[i] = score.get(i, 0.0) + 1.0 / (c + rank + 1)
            keep[i] = doc
    return [keep[i] for i in sorted(score, key=lambda i: -score[i])][:k]


class HybridSearch:
    def __init__(self, chunks, vector=None, keyword=None):
        self.vector = vector or VectorSearch(chunks)
        self.keyword = keyword or KeywordSearch(chunks)

    def search(self, question, k=3):
        return reciprocal_rank_fusion([self.vector.search(question, 10), self.keyword.search(question, 10)], k)


class RerankSearch:
    def __init__(self, chunks, hybrid=None):
        from sentence_transformers import CrossEncoder
        self.hybrid = hybrid or HybridSearch(chunks)
        self.model = CrossEncoder(RERANK_MODEL, device="cpu", revision=revision(RERANK_MODEL))

    def search(self, question, k=3):
        cands = self.hybrid.search(question, 10)
        scores = self.model.predict([(question, c.page_content) for c in cands])
        return [c for _, c in sorted(zip(scores, cands), key=lambda t: -t[0])][:k]


class VectorlessSearch:
    """Reasoning-style retrieval over the document tree, without any vectors.

    With an LLM: show it the table of contents and let it pick the sections (this is the "vectorless RAG" idea).
    Without one: score titles first, then sections inside the best documents, by shared rare words.
    """

    def __init__(self, chunks, llm=None):
        self.chunks, self.llm = chunks, llm
        self.words = [set(tokens(c.page_content)) for c in chunks]
        self.heads = [set(tokens(f"{c.metadata.get('title', '')} {c.metadata.get('section', '')} {c.metadata['doc']}")) for c in chunks]
        n = len(chunks)
        vocab = set().union(*self.words)
        self.idf = {w: math.log(1 + n / sum(w in s for s in self.words)) for w in vocab}

    def contents(self) -> str:
        lines, last = [], None
        for c in self.chunks:
            if c.metadata["doc"] != last:
                last = c.metadata["doc"]
                lines.append(f"{c.metadata['title']}:")
            lines.append(f"  [{c.metadata['id']}] {c.metadata['section']}")
        return "\n".join(lines)

    def _lexical(self, question, k):
        q = set(tokens(question))
        doc_score = {}
        sec = []
        for i, c in enumerate(self.chunks):
            body = sum(self.idf.get(w, 0) for w in q & self.words[i])
            head = sum(self.idf.get(w, 0) for w in q & self.heads[i])
            sec.append(body + 1.5 * head)
            d = c.metadata["doc"]
            doc_score[d] = doc_score.get(d, 0) + body + head
        top_docs = set(sorted(doc_score, key=lambda d: -doc_score[d])[:4])          # step 1: pick documents
        order = sorted((i for i, c in enumerate(self.chunks) if c.metadata["doc"] in top_docs), key=lambda i: -sec[i])
        return [self.chunks[i] for i in order[:k]]                                  # step 2: pick sections inside them

    def search(self, question, k=3):
        if self.llm is None:
            return self._lexical(question, k)
        prompt = (f"Table of contents of a shop's help pages:\n{self.contents()}\n\nCustomer question: {question}\n"
                  f"Reply with the numbers of the {k} sections most likely to contain the answer, best first, "
                  "as a comma separated list and nothing else.")
        reply = self.llm.invoke(prompt).content
        picked = []
        for m in re.findall(r"\d+", reply):
            i = int(m)
            if i < len(self.chunks) and i not in picked:
                picked.append(i)
        found = [self.chunks[i] for i in picked[:k]]
        for extra in self._lexical(question, k):                                    # fall back if the model gave too few
            if len(found) >= k:
                break
            if extra not in found:
                found.append(extra)
        return found


class GraphSearch:
    """Knowledge graph in Kuzu (an embedded graph database that speaks Cypher)."""

    def __init__(self, chunks, path=PROCESSED / "kb_graph.kuzu"):
        import kuzu
        for p in path.parent.glob(path.name + "*"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        self.chunks = chunks
        self.db = kuzu.Database(str(path))
        self.con = kuzu.Connection(self.db)
        q = self.con.execute
        q("CREATE NODE TABLE Page(name STRING, PRIMARY KEY(name))")
        q("CREATE NODE TABLE Section(id INT64, heading STRING, PRIMARY KEY(id))")
        q("CREATE NODE TABLE Term(word STRING, idf DOUBLE, PRIMARY KEY(word))")
        q("CREATE REL TABLE HAS(FROM Page TO Section)")
        q("CREATE REL TABLE MENTIONS(FROM Section TO Term, weight DOUBLE)")
        words = [tokens(c.page_content) for c in chunks]
        heads = [set(tokens(f"{c.metadata['title']} {c.metadata['section']}")) for c in chunks]
        vocab = sorted(set().union(*map(set, words)))
        n = len(chunks)
        for w in vocab:
            q("CREATE (:Term {word: $w, idf: $i})", {"w": w, "i": math.log(1 + n / sum(w in s for s in words))})
        for page in sorted({c.metadata["doc"] for c in chunks}):
            q("CREATE (:Page {name: $n})", {"n": page})
        for i, c in enumerate(chunks):
            q("CREATE (:Section {id: $i, heading: $h})", {"i": i, "h": c.metadata["section"]})
            q("MATCH (p:Page {name: $p}), (s:Section {id: $i}) CREATE (p)-[:HAS]->(s)", {"p": c.metadata["doc"], "i": i})
            for w in set(words[i]):
                weight = words[i].count(w) / (words[i].count(w) + 1.0) + (1.0 if w in heads[i] else 0.0)
                q("MATCH (s:Section {id: $i}), (t:Term {word: $w}) CREATE (s)-[:MENTIONS {weight: $x}]->(t)", {"i": i, "w": w, "x": weight})

    CYPHER = """
        MATCH (s:Section)-[m:MENTIONS]->(t:Term) WHERE t.word IN $words
        WITH s, sum(m.weight * t.idf) AS direct
        MATCH (p:Page)-[:HAS]->(s)
        WITH p, s, direct
        MATCH (p)-[:HAS]->(sib:Section)-[m2:MENTIONS]->(t2:Term) WHERE t2.word IN $words
        WITH s, direct, sum(m2.weight * t2.idf) AS page_score
        RETURN s.id AS id, direct + 0.25 * page_score AS score ORDER BY score DESC, id LIMIT $k
    """

    def search(self, question, k=3):
        words = tokens(question) or ["-"]
        res = self.con.execute(self.CYPHER, {"words": words, "k": k})
        out = []
        while res.has_next():
            out.append(self.chunks[res.get_next()[0]])
        return out


@lru_cache(maxsize=1)
def default_searcher():
    """The method the agent uses: plain vector search won the comparison in eval_rag.py (hybrid scored lower there)."""
    return VectorSearch(split_by_section(load_docs()))


# ---------------------------------------------------------------- answering
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are the help desk of an online gift shop. Answer ONLY from the context. "
               "If the context does not contain the answer, say you don't know and suggest contacting customer service. "
               "Answer in at most three sentences and name the page you used in square brackets.\n\nContext:\n{context}"),
    MessagesPlaceholder("history", optional=True),
    ("human", "{question}"),
])
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("human", "Conversation so far:\n{conversation}\n\nLast question: {question}\n\n"
              "Rewrite the last question so it makes sense on its own (replace words like 'it' or 'they'). "
              "Do NOT answer it. Reply with the rewritten question only, ending with a question mark."),
])


def standalone_question(llm, history: list, question: str) -> str:
    conversation = "\n".join(f"{'Customer' if m.type == 'human' else 'Assistant'}: {m.content}" for m in history[-6:])
    text = (REWRITE_PROMPT | llm | StrOutputParser()).invoke({"conversation": conversation, "question": question}).strip().strip('"')
    if text.endswith("?") and len(text) <= 200:
        return text
    # the model answered instead of rewriting: search with the previous question plus this one
    previous = next((m.content for m in reversed(history) if m.type == "human"), "")
    return f"{previous} {question}".strip()


def format_context(docs) -> str:
    return "\n\n".join(f"[{d.metadata['doc']}] {d.page_content}" for d in docs)


def answer(question: str, llm, searcher=None, history: list | None = None, k: int = 3) -> dict:
    """History-aware RAG written as LCEL chains (prompt | model | parser)."""
    searcher = searcher or default_searcher()
    standalone = standalone_question(llm, history, question) if history else question
    docs = searcher.search(standalone, k)
    text = (ANSWER_PROMPT | llm | StrOutputParser()).invoke(
        {"context": format_context(docs), "question": question, "history": history or []})
    return {"answer": text, "standalone_question": standalone, "sources": [d.metadata["doc"] for d in docs]}
