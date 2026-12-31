"""API security and behaviour, and the drift measures."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.common.paths import DB_PATH, MODELS
from src.shipit import api
from src.shipit.drift import psi, status

KEY = {"X-API-Key": "test-key-123"}
built = pytest.mark.skipif(not (DB_PATH.exists() and (MODELS / "recommender.joblib").exists()), reason="models not built")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SHIPIT_API_KEY", KEY["X-API-Key"])
    api._hits.clear()
    return TestClient(api.app)


def test_health_is_open_and_everything_else_needs_the_key(client):
    assert client.get("/health").status_code == 200
    for path in ("/metrics", "/customers/12347", "/products?q=cake", "/autocomplete?q=red"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/sentiment", json={"text": "good"}).status_code == 401
    assert client.post("/ask", json={"message": "hi"}).status_code == 401


def test_no_configured_key_means_closed(monkeypatch):
    monkeypatch.delenv("SHIPIT_API_KEY", raising=False)
    assert TestClient(api.app).get("/metrics", headers=KEY).status_code == 503


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(api, "RATE_PER_MINUTE", 3)
    codes = [client.get("/metrics", headers=KEY).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_input_limits(client):
    assert client.post("/sentiment", headers=KEY, json={"text": "x" * 5000}).status_code == 422
    assert client.post("/ask", headers=KEY, json={"message": "hi", "conversation_id": "../x"}).status_code == 422
    assert client.get("/products?q=a", headers=KEY).status_code == 422


@built
def test_model_endpoints(client):
    assert client.get("/customers/12347", headers=KEY).json()["orders"] > 0
    assert client.get("/customers/1", headers=KEY).status_code == 404
    code = client.get("/products?q=regency teacup", headers=KEY).json()[0]["stock_code"]
    assert len(client.get(f"/recommendations/{code}", headers=KEY).json()) == 5
    assert client.get("/recommendations/NOPE", headers=KEY).status_code == 404
    assert client.post("/sentiment", headers=KEY, json={"text": "Absolutely wonderful, I love it"}).json()["label"] == "positive"
    assert client.post("/sentiment", headers=KEY, json={"text": "Terrible quality, broke at once, waste of money"}).json()["label"] == "negative"
    assert len(client.get("/autocomplete?q=white hanging", headers=KEY).json()["suggestions"]) == 3


@built
def test_ask_keeps_customers_conversations_apart(client, monkeypatch):
    from src.shoppilot.agent import build_agent
    from src.shoppilot.llm import ScriptedChatModel
    llm = ScriptedChatModel(script=[AIMessage("one"), AIMessage("two")], calls=[])
    monkeypatch.setattr(api, "_agent", build_agent(llm, "customer", look_first=False))
    first = client.post("/ask", headers=KEY, json={"message": "my favourite colour is blue", "customer_id": 1}).json()
    other = client.post("/ask", headers=KEY, json={"message": "what did I say?", "customer_id": 2,
                                                   "conversation_id": first["conversation_id"]}).json()
    assert first["answer"] == "one" and other["answer"] == "two"
    assert not any("blue" in str(m.content) for m in llm.calls[-1])


@pytest.mark.parametrize("body", [b'{"text": 1e999}', b'{"text": NaN}', b'{"text": "\\ud800"}', b"{", b"[" * 5000])
def test_broken_bodies_are_refused_not_crashed_on(monkeypatch, body):
    monkeypatch.setenv("SHIPIT_API_KEY", KEY["X-API-Key"])
    api._hits.clear()
    reply = TestClient(api.app, raise_server_exceptions=False).post(
        "/sentiment", headers={**KEY, "content-type": "application/json"}, content=body)
    assert reply.status_code in (400, 422), reply.text
    assert "1e999" not in reply.text


def test_oversized_request_is_stopped_early(client):
    big = b'{"text": "' + b"a" * (api.MAX_BODY_BYTES + 10) + b'"}'
    assert client.post("/sentiment", headers={**KEY, "content-type": "application/json"}, content=big).status_code == 413
    assert client.post("/sentiment", content=big).status_code == 413          # refused even without a key


def test_impossible_customer_numbers_are_refused(client):
    assert client.get(f"/customers/{10**30}", headers=KEY).status_code == 422
    assert client.post("/ask", headers=KEY, json={"message": "hi", "customer_id": 10**30}).status_code == 422


def test_psi_is_zero_for_same_data_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) < 0.001 and status(psi(a, rng.normal(0, 1, 5000))) == "stable"
    assert status(psi(a, rng.normal(2, 1, 5000))) == "BIG CHANGE"
    assert psi(np.zeros(100), np.zeros(100)) < 0.001


def test_psi_sees_changes_in_columns_with_few_values():
    def yes_no(share):
        return np.r_[np.ones(int(share * 1000)), np.zeros(1000 - int(share * 1000))]
    assert status(psi(yes_no(0.92), yes_no(0.90))) == "stable"
    assert status(psi(yes_no(0.92), yes_no(0.50))) == status(psi(yes_no(0.92), yes_no(0.0))) == "BIG CHANGE"
    assert status(psi(np.full(100, 5), np.full(100, 9))) == "BIG CHANGE"          # a constant that changed
    mostly_zero = np.r_[np.zeros(950), np.arange(1, 51)]                            # many values, but one fills the quantiles
    assert psi(mostly_zero, mostly_zero) < 0.001 and status(psi(mostly_zero, np.arange(1000))) == "BIG CHANGE"


@built
def test_refund_waits_until_staff_decide(client, monkeypatch, tmp_path):
    from src.shoppilot import orders
    from src.shoppilot.agent import build_agent
    from src.shoppilot.llm import ScriptedChatModel
    ledger = tmp_path / "refunds.db"
    monkeypatch.setattr(orders, "LEDGER", ledger)
    monkeypatch.setenv("SHIPIT_STAFF_KEY", "staff-key-456")
    staff = {"X-Staff-Key": "staff-key-456"}
    ask_refund = AIMessage("", tool_calls=[{"name": "request_refund", "id": "1",
                                           "args": {"invoice": "489434", "amount_gbp": 10.0, "reason": "broken ![x](http://evil.example)"}}])
    monkeypatch.setattr(api, "_agent", build_agent(ScriptedChatModel(script=[ask_refund, AIMessage("Done.")], calls=[]), "customer"))
    api._pending.clear()
    reply = client.post("/ask", headers=KEY, json={"message": "refund order 489434, it is broken", "customer_id": 13085}).json()
    assert reply["needs_approval"]
    assert client.get("/approvals", headers=KEY).status_code == 401              # the shop's key is not enough
    waiting = client.get("/approvals", headers=staff).json()
    assert waiting[0]["amount_gbp"] == 10.0 and "evil.example" not in waiting[0]["reason"]
    path = f"/approvals/{waiting[0]['id']}"
    assert client.post(path, headers=staff, json={"approve": True, "approver": "  "}).status_code == 422
    assert client.post(path, headers=staff, json={"approve": True, "approver": "Asha"}).status_code == 200
    assert client.post(path, headers=staff, json={"approve": True, "approver": "Asha"}).status_code == 404   # not twice
    assert orders.refunded_so_far("489434", ledger) == 10.0


class _FakeGraph:
    """Stands in for the agent, so the API's own bookkeeping is tested without a model or database."""

    def get_state(self, config):
        return SimpleNamespace(interrupts=(), values={})


@pytest.fixture
def fresh_queue(monkeypatch):
    monkeypatch.setattr(api, "_agent", _FakeGraph())
    monkeypatch.setattr(api, "_pending", {})
    monkeypatch.setattr(api, "_threads", {})


def test_one_conversation_runs_one_turn_at_a_time(client, monkeypatch, fresh_queue):
    """Two messages at once on one conversation could each open a refund; the second must wait for the first."""
    from src.shoppilot import agent
    started, finish = threading.Event(), threading.Event()

    def slow_turn(graph, text, config):
        if not started.is_set():                         # only the first turn is slow
            started.set()
            finish.wait(10)
        return {"answer": "ok", "tools_used": [], "pending": None, "interrupt_id": None}
    monkeypatch.setattr(agent, "ask", slow_turn)
    body = {"message": "hi", "customer_id": 1, "conversation_id": "abc"}
    first = []
    runner = threading.Thread(target=lambda: first.append(api.ask(api.Ask(**body))), daemon=True)
    runner.start()
    assert started.wait(10)
    assert client.post("/ask", headers=KEY, json=body).status_code == 409
    assert client.post("/ask", headers=KEY, json={**body, "conversation_id": "abd"}).status_code == 200   # others go on
    finish.set()
    runner.join(10)
    assert first[0]["answer"] == "ok"
    assert client.post("/ask", headers=KEY, json=body).status_code == 200                 # free again


def test_a_waiting_refund_holds_the_conversation_and_staff_answer_the_one_they_saw(client, monkeypatch, fresh_queue):
    from src.shoppilot import agent
    monkeypatch.setenv("SHIPIT_STAFF_KEY", "staff-key-456")
    staff = {"X-Staff-Key": "staff-key-456"}
    refund = {"invoice": "489434", "customer_id": 1, "amount_gbp": 5.0, "order_total_gbp": 50.0, "returned_since_gbp": 0,
              "reason": "broken"}
    turns, decisions = [], []

    def turn(graph, text, config):
        turns.append(text)
        return {"answer": "", "tools_used": ["request_refund"], "pending": refund, "interrupt_id": "pause-1"}

    def decide(graph, approved, approver, config, interrupt_id=None):
        decisions.append(interrupt_id)
        return {"answer": "Done.", "pending": None}
    monkeypatch.setattr(agent, "ask", turn)
    monkeypatch.setattr(agent, "resume", decide)
    body = {"message": "refund 5 pounds", "customer_id": 1, "conversation_id": "def"}
    assert client.post("/ask", headers=KEY, json=body).json()["needs_approval"]
    again = client.post("/ask", headers=KEY, json={**body, "message": "refund 500 pounds"}).json()
    assert again["needs_approval"] and turns == ["refund 5 pounds"]           # the second request never reached the agent
    waiting = client.get("/approvals", headers=staff).json()
    assert [w["amount_gbp"] for w in waiting] == [5.0]
    assert client.post(f"/approvals/{waiting[0]['id']}", headers=staff, json={"approve": True, "approver": "Asha"}).status_code == 200
    assert decisions == ["pause-1"]                                           # the decision names the pause staff were shown
    client.post("/ask", headers=KEY, json={**body, "message": "thanks"})
    assert turns == ["refund 5 pounds", "thanks"]                             # the conversation is free after the decision


def test_an_open_refund_missing_from_the_list_is_listed_again(client, monkeypatch, fresh_queue):
    """A pause the staff list does not hold must be listed, not left waiting where nobody can answer it."""
    from src.shoppilot import agent
    monkeypatch.setenv("SHIPIT_STAFF_KEY", "staff-key-456")
    staff = {"X-Staff-Key": "staff-key-456"}
    refund = {"invoice": "489434", "customer_id": 1, "amount_gbp": 5.0, "order_total_gbp": 50.0, "returned_since_gbp": 0,
              "reason": "broken"}
    graph = SimpleNamespace(pause=SimpleNamespace(id="pause-1", value=refund))
    graph.get_state = lambda config: SimpleNamespace(interrupts=(graph.pause,), values={})
    monkeypatch.setattr(api, "_agent", graph)
    turns, decisions = [], []
    monkeypatch.setattr(agent, "ask", lambda g, text, config: turns.append(text))

    def decide(g, approved, approver, config, interrupt_id=None):
        decisions.append(interrupt_id)
        if interrupt_id != graph.pause.id:
            raise LookupError("not this pause")
        return {"answer": "Done.", "pending": None}
    monkeypatch.setattr(agent, "resume", decide)
    body = {"message": "refund 5 pounds", "customer_id": 1, "conversation_id": "beef"}
    assert client.post("/ask", headers=KEY, json=body).json()["needs_approval"] and turns == []
    first = client.get("/approvals", headers=staff).json()
    assert [w["amount_gbp"] for w in first] == [5.0]
    graph.pause = SimpleNamespace(id="pause-2", value={**refund, "amount_gbp": 7.0})   # the open pause changed meanwhile
    stale = client.post(f"/approvals/{first[0]['id']}", headers=staff, json={"approve": True, "approver": "Asha"})
    assert stale.status_code == 409
    now = client.get("/approvals", headers=staff).json()
    assert [w["amount_gbp"] for w in now] == [7.0]                            # the pause that is open is listed instead
    assert client.post("/ask", headers=KEY, json=body).json()["needs_approval"] and turns == []
    assert client.post(f"/approvals/{now[0]['id']}", headers=staff, json={"approve": True, "approver": "Asha"}).status_code == 200
    assert decisions == ["pause-1", "pause-2"]


def test_approvals_are_off_without_a_separate_staff_key(client, monkeypatch):
    monkeypatch.delenv("SHIPIT_STAFF_KEY", raising=False)
    assert client.get("/approvals").status_code == 503
    monkeypatch.setenv("SHIPIT_STAFF_KEY", KEY["X-API-Key"])
    assert client.get("/approvals", headers={"X-Staff-Key": KEY["X-API-Key"]}).status_code == 503
