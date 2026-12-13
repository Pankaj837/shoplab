"""Self-checking RAG as a LangGraph loop (agentic RAG):

    retrieve -> grade --(nothing relevant, first time)--> rewrite -> retrieve
                  |
               generate -> check that the answer is supported -> END
"""
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from src.shoppilot.rag import ANSWER_PROMPT, default_searcher, format_context

UNKNOWN = "I don't know that from our help pages. Please contact customer service."


class Verdict(BaseModel):
    answer: Literal["yes", "no"]


class RagState(TypedDict, total=False):
    question: str
    query: str
    docs: list
    rewrites: int
    answer: str
    supported: bool


def build_rag_graph(llm, searcher=None):
    judge = llm.with_structured_output(Verdict)

    def retrieve(s):
        return {"docs": (searcher or default_searcher()).search(s.get("query") or s["question"], 3)}

    def grade(s):
        keep = [d for d in s["docs"] if judge.invoke(
            f"Could this text help answer the question? Answer yes or no.\nQuestion: {s['question']}\nText: {d.page_content}").answer == "yes"]
        return {"docs": keep}

    def after_grade(s) -> str:
        if s["docs"]:
            return "generate"
        return "rewrite" if s.get("rewrites", 0) < 1 else "give_up"

    def rewrite(s):
        q = llm.invoke(f"Rewrite this shop customer question using clear words a help page would use. Reply with the question only.\n{s['question']}").content
        return {"query": q.strip(), "rewrites": s.get("rewrites", 0) + 1}

    def generate(s):
        msgs = ANSWER_PROMPT.invoke({"context": format_context(s["docs"]), "question": s["question"]})
        return {"answer": llm.invoke(msgs).content.strip()}

    def verify(s):
        ok = judge.invoke("Is every factual claim in the answer stated in the context? Answer yes or no.\n"
                          f"Context: {format_context(s['docs'])}\nAnswer: {s['answer']}").answer == "yes"
        return {"supported": ok} if ok else {"supported": False, "answer": UNKNOWN}

    g = StateGraph(RagState)
    for name, fn in (("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("generate", generate), ("verify", verify)):
        g.add_node(name, fn)
    g.add_node("give_up", lambda s: {"answer": UNKNOWN, "supported": False})
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "give_up"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "verify")
    g.add_edge("verify", END)
    g.add_edge("give_up", END)
    return g.compile()
