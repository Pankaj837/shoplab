"""RAG, the report team, studio jobs, the v1 agent, graph guard and the MCP server (no real language model)."""
import asyncio
import json
from datetime import date

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.common.paths import DB_PATH, MODELS, ROOT
from src.shoppilot import facts, rag, studio
from src.shoppilot.llm import ScriptedChatModel
from src.shoppilot.product_graph import check_cypher
from src.shoppilot.team import build_team

needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="store database not built")


def model(*texts):
    return ScriptedChatModel(script=[AIMessage(t) for t in texts], calls=[])


def test_chunks_and_lexical_searchers_find_the_right_page(tmp_path):
    chunks = rag.split_by_section(rag.load_docs())
    assert len(chunks) > 30 and all(c.metadata["section"] for c in chunks)
    for searcher in (rag.KeywordSearch(chunks), rag.VectorlessSearch(chunks), rag.GraphSearch(chunks, tmp_path / "g.kuzu")):
        assert searcher.search("How much does express delivery cost?", 3)[0].metadata["doc"] == "shipping-uk"


def test_rank_fusion_prefers_items_both_lists_like():
    chunks = rag.split_by_section(rag.load_docs())[:4]
    fused = rag.reciprocal_rank_fusion([[chunks[0], chunks[1]], [chunks[2], chunks[1]]], k=3)
    assert fused[0].metadata["id"] == chunks[1].metadata["id"]


def test_follow_up_questions_are_rewritten_before_searching():
    chunks = rag.split_by_section(rag.load_docs())
    llm = model("How long do lantern batteries last?", "About 40 hours.")
    out = rag.answer("How long do they last?", llm, searcher=rag.KeywordSearch(chunks),
                     history=[HumanMessage("What batteries does the lantern need?"), AIMessage("AA.")])
    assert out["standalone_question"] == "How long do lantern batteries last?" and out["answer"] == "About 40 hours."


def test_rewrite_that_answers_instead_falls_back_to_the_previous_question():
    history = [HumanMessage("What batteries does the lantern need?"), AIMessage("AA.")]
    got = rag.standalone_question(model("It is not recommended to leave it outside."), history, "Can it stay in the rain?")
    assert got == "What batteries does the lantern need? Can it stay in the rain?"


def test_revenue_direction_is_written_by_code():
    from src.shoppilot.team import change_words
    assert change_words(2.3) == "up 2.3%" and change_words(-2.5) == "down 2.5%" and change_words(0) == "unchanged"


def test_judge_layer_blocks_when_the_model_says_unsafe():
    from src.shoppilot.agent import ask, build_agent, run_config
    llm = model("never used")
    out = ask(build_agent(llm, "customer", judge=model("UNSAFE")), "reworded attack", run_config())
    assert "can't help" in out["answer"] and llm.calls == []
    ok = ask(build_agent(model("Hi."), "customer", judge=model("SAFE")), "hello", run_config())
    assert ok["answer"] == "Hi."


def refund_tool():
    """A stand-in for request_refund that pauses like the real one, so no database is needed."""
    from langchain_core.tools import tool
    from langgraph.types import interrupt

    @tool
    def request_refund(invoice: str, amount_gbp: float) -> str:
        """Ask for a refund."""
        decision = interrupt({"invoice": invoice, "amount_gbp": amount_gbp})
        return f"{amount_gbp} {'approved' if decision['approved'] else 'refused'}"
    return request_refund


def refund_calls(*amounts):
    return AIMessage("", tool_calls=[{"name": "request_refund", "args": {"invoice": "489434", "amount_gbp": a},
                                      "id": f"r{i}", "type": "tool_call"} for i, a in enumerate(amounts)])


def test_two_refunds_in_one_reply_are_refused_not_half_done():
    from src.shoppilot.agent import ONE_REFUND, ask, build_agent, run_config
    llm = ScriptedChatModel(script=[refund_calls(5.0, 500.0)], calls=[])
    out = ask(build_agent(llm, "customer", tools=[refund_tool()]), "refund both orders", run_config("customer", 1))
    assert out["pending"] is None and out["answer"] == ONE_REFUND and out["tool_results"] == []


def test_a_decision_only_answers_the_refund_staff_were_shown():
    from src.shoppilot.agent import ask, build_agent, resume, run_config
    llm = ScriptedChatModel(script=[refund_calls(5.0), AIMessage("Asked."), refund_calls(500.0), AIMessage("Asked.")], calls=[])
    graph, cfg = build_agent(llm, "customer", tools=[refund_tool()]), run_config("customer", 1)
    small = ask(graph, "refund 5 pounds on order 489434", cfg)
    assert small["pending"]["amount_gbp"] == 5.0 and small["interrupt_id"]
    assert resume(graph, True, "Asha", cfg, small["interrupt_id"])["tool_results"] == ["5.0 approved"]
    big = ask(graph, "now refund 500 pounds", cfg)
    assert big["pending"]["amount_gbp"] == 500.0 and big["interrupt_id"] != small["interrupt_id"]
    with pytest.raises(LookupError):                     # approving the 5 pound request cannot pay the 500 pound one
        resume(graph, True, "Asha", cfg, small["interrupt_id"])
    assert graph.get_state(cfg).interrupts               # still waiting: nothing was applied
    assert resume(graph, False, "Asha", cfg, big["interrupt_id"])["tool_results"] == ["500.0 refused"]


def test_deep_agent_note_with_invented_numbers_is_marked(tmp_path):
    from langchain_core.messages import ToolMessage

    from src.shoppilot.deep import check_note
    messages = [HumanMessage("sales note"), ToolMessage("revenue_gbp: 309378", name="last_week_facts", tool_call_id="1")]
    note = tmp_path / "result.md"
    note.write_text("Sales were 309378 pounds.", encoding="utf-8")
    assert check_note(messages, note) == []
    note.write_text("Sales were 500 pounds.", encoding="utf-8")
    assert check_note(messages, note) and note.read_text(encoding="utf-8").startswith("> NOT VERIFIED")


def test_news_citations_are_set_by_code():
    from src.shoppilot.studio import cite_by_overlap
    hits = [{"title": "Candle sales rise before Christmas", "body": "Shoppers bought more candles"},
            {"title": "Delivery firms warn of December delays", "body": "Parcel companies expect delays"}]
    out = cite_by_overlap("- Parcel delivery firms warn of delays [7]\n- Aliens landed yesterday [1]", hits)
    assert out == "- Parcel delivery firms warn of delays [2]"


def test_paid_services_are_refused_unless_switched_on(monkeypatch):
    from src.shoppilot import llm
    monkeypatch.setattr(llm, "load_env", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.delenv("ALLOW_PAID_SERVICES", raising=False)
    assert "openai" not in llm.available_providers()
    for provider in ("openai", "bedrock"):
        with pytest.raises(RuntimeError, match="costs money"):
            llm.build(provider)
    monkeypatch.setenv("ALLOW_PAID_SERVICES", "yes")
    assert "openai" in llm.available_providers()


def test_number_checker():
    f = {"revenue": 245123, "change": -3.4, "week": "2011-12-04"}
    assert facts.unsupported_numbers("Revenue was 245,123 pounds (about 245k), down 3.4 percent in 2011.", f) == []
    assert facts.unsupported_numbers("Revenue was 300,000 pounds.", f) == ["300000"]


@needs_db
def test_team_rewrites_once_then_drops_unchecked_summary():
    llm = model("- Revenue was 999999999 pounds.", "- Revenue was 888888888 pounds.")
    out = build_team(llm).invoke({"end": date(2011, 12, 4)})
    assert out["attempts"] == 2 and "removed" in out["report"] and "Weekly report" in out["report"]


@needs_db
def test_team_rejects_real_figures_pinned_on_the_wrong_group():
    """Every number here exists in the facts, but the model may not write numbers at all."""
    sales = facts.sales_facts(date(2011, 12, 4))
    figure = f"{sales['this_week']['revenue_gbp']:,}"
    llm = model(f"Suggested action: the Heavy returners brought {figure}, keep them.", "Suggested action: thank your best customers.")
    out = build_team(llm).invoke({"end": date(2011, 12, 4)})
    assert out["attempts"] == 2 and figure not in out["draft"] and "thank your best customers" in out["report"]
    top = out["customers"]["by_segment"][0]
    assert f"The {top['segment']} group brought the most: GBP {top['revenue_gbp']:,}" in out["report"]


@needs_db
def test_team_keeps_a_clean_summary():
    out = build_team(model("- A good week. Suggested action: restock the top product.")).invoke({"end": date(2011, 12, 4)})
    assert out["attempts"] == 1 and "A good week" in out["report"]


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://127.0.0.1:4000/", "http://localhost/", "http://192.168.1.1/", "ftp://example.com"])
def test_summariser_refuses_local_addresses(url):
    with pytest.raises(ValueError):
        studio.check_public_url(url)


def test_youtube_links_and_map_reduce():
    assert studio.youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert studio.youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=3") == "dQw4w9WgXcQ"
    assert studio.youtube_id("https://example.com/watch?v=dQw4w9WgXcQ") is None
    short = studio.summarise(model("short summary"), "A short text.")
    assert short["method"] == "stuff"
    long = studio.summarise(model("a", "b", "c", "final"), "word " * 2500, chunk_size=5000)
    assert long["method"] == "map-reduce" and long["summary"] == "final"


def test_news_digest_lists_sources():
    text = studio.news_digest(model("- Candles are popular [1]"), "gifts",
                              search=lambda q: [{"title": "Candle sales", "body": "up", "url": "https://example.com/a"}])
    assert "https://example.com/a" in text and "Candles are popular" in text


@pytest.mark.parametrize("bad", ["CREATE (:Product {code:'x'})", "MATCH (p) DELETE p", "MATCH (p) SET p.name='x' RETURN p",
                                 "COPY Product FROM 'x.csv'", "MATCH (p) RETURN p; DROP TABLE Product", "MATCH (p:Product)"])
def test_graph_queries_must_be_read_only(bad):
    with pytest.raises(ValueError):
        check_cypher(bad)


def test_graph_query_gets_a_limit_and_strings_are_ignored_by_the_check():
    assert check_cypher("MATCH (p:Product) WHERE p.name CONTAINS 'SET' RETURN p.name").endswith("LIMIT 25")


@needs_db
def test_v1_agent_redacts_personal_data():
    from src.shoppilot.agent_v1 import build_v1_agent
    llm = model("Hello.")
    agent = build_v1_agent(llm, "customer")
    agent.invoke({"messages": [{"role": "user", "content": "my email is a.b@example.com"}]},
                 {"configurable": {"thread_id": "t1"}})
    assert "a.b@example.com" not in " ".join(str(m.content) for m in llm.calls[-1])


@needs_db
@pytest.mark.skipif(not (MODELS / "recommender.joblib").exists(), reason="models not built")
def test_mcp_server_lists_and_runs_tools():
    from mcp import Client

    from src.shoppilot.mcp_server import server

    async def go():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            ok = await client.call_tool("sales_sql", {"query": "select count(*) from customers"})
            bad = await client.call_tool("sales_sql", {"query": "delete from sales"})
            return names, ok.content[0].text, bad.content[0].text

    names, ok, bad = asyncio.run(go())
    assert {"search_policy", "find_products", "recommend_products", "customer_insights", "sales_sql", "review_sentiment"} == names
    assert json.loads(ok)["rows"][0][0] > 5000 and "error" in json.loads(bad)


@pytest.mark.parametrize("query", [
    "MATCH (p:Product) /*'*/ CREATE (:Product {code: '9'}) /*'*/ RETURN p.name",
    "MATCH (p:Product) RETURN p.name AS `a'`; MATCH (p:Product) DELETE p; MATCH (p:Product) RETURN 'z' AS b",
    "MATCH (p:Product) // '\nDELETE p RETURN p",
])
def test_graph_query_cannot_hide_a_write(query):
    with pytest.raises(ValueError):
        check_cypher(query)


def test_searching_the_same_pages_twice_gives_no_duplicates():
    pytest.importorskip("langchain_chroma")
    from src.shoppilot import rag
    chunks = rag.split_by_section(rag.load_docs())
    try:
        rag.VectorSearch(chunks)
    except Exception as e:                       # the embedding model is not downloaded (a fresh CI machine, offline)
        pytest.skip(f"embedding model not available: {type(e).__name__}")
    ids = [d.metadata["id"] for d in rag.VectorSearch(chunks).search("How long do I have to return something?", 3)]
    assert len(ids) == len(set(ids)) == 3


def test_the_unseen_questions_are_the_ones_that_were_scored_and_can_be_answered():
    """The reports carry a fingerprint of the question file, so questions cannot be edited after the score is known. (The chat
    key phrases were made specific later and the stored answers scored again: those reports keep the earlier fingerprint too.)"""
    import hashlib

    from src.shoppilot.key_facts import has_phrase
    folder = ROOT / "3-shoppilot"
    pages = {p.stem: " ".join(p.read_text(encoding="utf-8").lower().split()) for p in (folder / "knowledge").glob("*.md")}
    scored = {}
    for name, rep in (("unseen_questions", "unseen_eval"), ("chat_practice", "chat_practice_eval"), ("chat_unseen", "chat_eval")):
        raw = (folder / f"{name}.json").read_bytes()
        assert json.loads((folder / "reports" / f"{rep}.json").read_text(encoding="utf-8"))["questions_sha256"] == hashlib.sha256(raw).hexdigest(), name
        scored[name] = json.loads(raw)
    for q in scored["unseen_questions"]["policy"]:
        assert all(w in pages[q["doc"]] for w in q["must_contain"]), q["question"]
    for name in ("chat_practice", "chat_unseen"):
        for q in scored[name]["on_the_pages"]:
            assert any(has_phrase(pages[q["doc"]], w) for w in q["any_of"]), q["question"]
