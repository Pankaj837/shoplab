"""P4 - one HTTP service for the models and the assistant.

Run:  SHIPIT_API_KEY=<any long text> setup/py.sh -m uvicorn src.shipit.api:app --port 8000
Docs: http://localhost:8000/docs

Security choices: every endpoint except /health needs the X-API-Key header; with no key configured the
service refuses requests (safe default); inputs have size limits; a simple per-minute limit.
The API is meant to be called by a trusted shop backend, which says which customer is signed in.

Refunds: /ask only asks. A staff member lists them at /approvals and decides at /approvals/{id} with a second,
different key (SHIPIT_STAFF_KEY, header X-Staff-Key), so the shop backend alone can never approve money.
Waiting requests live in memory: they are lost if the service restarts (nothing was paid, the customer asks again).
One conversation does one thing at a time: while a turn runs or a refund waits, /ask on it is refused or told to wait,
and a decision answers exactly the pause the staff member was shown.
"""
import logging
import os
import secrets
import threading
import time
import uuid
from collections import Counter, deque

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

log = logging.getLogger("shipit")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="Great Project API", version="1.0")
RATE_PER_MINUTE = int(os.environ.get("SHIPIT_RATE_PER_MINUTE", "60"))
MAX_BODY_BYTES = 64 * 1024              # the longest real request (a 4,000 character review) is far smaller
MAX_WAITING = 500                       # refund requests waiting for staff
MAX_CUSTOMER_ID = 2**31 - 1
_hits: deque = deque()
_hits_lock = threading.Lock()
_pending: dict = {}                     # approval id -> {"config", "payload", "interrupt_id", "thread"}
_threads: dict = {}                     # conversation thread -> RUNNING, or the approval id it waits on
_threads_lock = threading.Lock()        # guards _pending and _threads together
RUNNING = "running"
_stats = Counter()
_seconds = Counter()
_stats_lock = threading.Lock()


class LimitBody:
    """Stops reading a request as soon as it is bigger than MAX_BODY_BYTES, before anything parses it."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] != "http.request":          # the client went away
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > MAX_BODY_BYTES:
                return await JSONResponse({"detail": "The request is too large."}, status_code=413)(scope, receive, send)
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.app(scope, replay, send)


app.add_middleware(LimitBody)


@app.exception_handler(RequestValidationError)
def invalid_request(_request: Request, exc: RequestValidationError):
    """Says what is wrong without sending the input back (echoing a value such as 1e999 once crashed the service)."""
    return JSONResponse({"detail": [{k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()[:10]]}, status_code=422)


def require_key(x_api_key: str | None = Header(default=None)):
    expected = os.environ.get("SHIPIT_API_KEY", "")
    if not expected:
        raise HTTPException(503, "The service has no API key configured.")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong API key.")
    rate_limit()


def rate_limit():
    with _hits_lock:
        now = time.time()
        while _hits and now - _hits[0] > 60:
            _hits.popleft()
        if len(_hits) >= RATE_PER_MINUTE:
            raise HTTPException(429, "Too many requests, wait a minute.")
        _hits.append(now)


def require_staff(x_staff_key: str | None = Header(default=None)):
    expected = os.environ.get("SHIPIT_STAFF_KEY", "")
    if not expected or expected == os.environ.get("SHIPIT_API_KEY", ""):
        raise HTTPException(503, "Approvals are off: set SHIPIT_STAFF_KEY to a key different from SHIPIT_API_KEY.")
    if not x_staff_key or not secrets.compare_digest(x_staff_key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong staff key.")
    rate_limit()


@app.middleware("http")
async def measure(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    route = request.scope.get("route")
    name = getattr(route, "path", "unmatched")          # the route pattern, so ids are not logged
    with _stats_lock:
        _stats[(name, response.status_code)] += 1
        _seconds[name] += time.time() - t0
    log.info("%s %s %s %.0fms", request.method, name, response.status_code, 1000 * (time.time() - t0))
    return response


@app.get("/health")
def health():
    from src.common.paths import DB_PATH, MODELS
    return {"status": "ok", "database": DB_PATH.exists(), "models": sorted(p.name for p in MODELS.iterdir()) if MODELS.exists() else []}


@app.get("/metrics", dependencies=[Depends(require_key)])
def metrics():
    with _stats_lock:                                    # a copy, so new requests cannot change it while we read
        stats, seconds = dict(_stats), dict(_seconds)
    totals = Counter()
    for (name, _), n in stats.items():
        totals[name] += n
    return {"requests": [{"route": r, "status": s, "count": n} for (r, s), n in sorted(stats.items())],
            "mean_ms": {r: round(1000 * seconds[r] / n, 1) for r, n in totals.items()}}


@app.get("/customers/{customer_id}", dependencies=[Depends(require_key)])
def customer(customer_id: int = Path(ge=0, le=MAX_CUSTOMER_ID)):
    from src.storebrain.serving import customer_profile
    out = customer_profile(customer_id)
    if "error" in out:
        raise HTTPException(404, out["error"])
    return out


@app.get("/products", dependencies=[Depends(require_key)])
def products(q: str, n: int = 5):
    if not 2 <= len(q) <= 80:
        raise HTTPException(422, "q must be 2 to 80 characters.")
    from src.storebrain.serving import find_product
    return find_product(q, max(1, min(n, 20)))


@app.get("/recommendations/{stock_code}", dependencies=[Depends(require_key)])
def recommendations(stock_code: str, n: int = 5):
    from src.storebrain.serving import recommend
    out = recommend(stock_code[:20], max(1, min(n, 20)))
    if not out:
        raise HTTPException(404, "Unknown product code.")
    return out


class Review(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@app.post("/sentiment", dependencies=[Depends(require_key)])
def sentiment(review: Review):
    from src.reviewlens.serving import sentiment as run
    out = run(review.text)
    if "error" in out:
        raise HTTPException(422, out["error"])
    return out


@app.get("/autocomplete", dependencies=[Depends(require_key)])
def autocomplete(q: str):
    if not 1 <= len(q) <= 80:
        raise HTTPException(422, "q must be 1 to 80 characters.")
    from src.reviewlens.serving import autocomplete as run
    return {"suggestions": run(q)}


class Ask(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    customer_id: int | None = Field(default=None, ge=0, le=MAX_CUSTOMER_ID)
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[a-f0-9]+$")


_agent = None


def get_agent():
    """Built on first use, so the service starts even when no language model is available."""
    global _agent
    if _agent is None:
        from src.shoppilot.agent import build_agent, default_judge
        from src.shoppilot.llm import get_model
        llm = get_model()
        _agent = build_agent(llm, "customer", judge=default_judge(llm))
    return _agent


@app.post("/ask", dependencies=[Depends(require_key)])
def ask(body: Ask):
    from src.shoppilot.agent import ask as turn
    from src.shoppilot.agent import open_pause, run_config
    try:
        agent = get_agent()
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    conversation = body.conversation_id or uuid.uuid4().hex
    # The thread is tied to the customer, so one customer cannot continue another one's conversation.
    thread = f"{body.customer_id}:{conversation}"
    config = run_config("customer", body.customer_id, thread=thread)
    waiting = {"conversation_id": conversation, "answer": "Your refund request is waiting for a staff member.",
               "tools_used": [], "needs_approval": True}
    with _threads_lock:                                 # checked and claimed in one step, so two turns cannot overlap
        if _threads.get(thread) == RUNNING:
            raise HTTPException(409, "This conversation is still busy; wait for the reply and try again.")
        if thread in _threads:
            return waiting
        if len(_pending) >= MAX_WAITING:                 # memory has a limit; staff must clear the list first
            raise HTTPException(503, "Too many refund requests are waiting; please try again later.")
        _threads[thread] = RUNNING
    out = None
    try:
        out = open_pause(agent, config)
        if out:                                         # paused but not on the staff list: wait_for_staff lists it
            return waiting
        out = turn(agent, body.message, config)
    except Exception as e:                              # e.g. the local model server is not running
        log.exception("the assistant failed")
        raise HTTPException(503, "The language model is not available right now.") from e
    finally:
        wait_for_staff(thread, config, out)
    answer = "Your refund request has been sent to a staff member for approval." if out["pending"] else out["answer"]
    return {"conversation_id": conversation, "answer": answer, "tools_used": out["tools_used"],
            "needs_approval": bool(out["pending"])}


def wait_for_staff(thread: str, config: dict, out: dict | None):
    """Ends a turn or decision on a thread: a new refund pause is listed for staff and keeps the thread; else it is freed."""
    with _threads_lock:
        if out and out["pending"]:
            approval = uuid.uuid4().hex
            _pending[approval] = {"config": config, "payload": out["pending"], "interrupt_id": out.get("interrupt_id"),
                                  "thread": thread}
            _threads[thread] = approval
        else:
            _threads.pop(thread, None)


@app.get("/approvals", dependencies=[Depends(require_staff)])
def approvals():
    from src.common.markdown import strip_links
    keys = ("invoice", "customer_id", "amount_gbp", "order_total_gbp", "returned_since_gbp", "reason")
    with _threads_lock:
        waiting = list(_pending.items())
    return [{"id": i, **{k: p["payload"][k] for k in keys}, "reason": strip_links(str(p["payload"]["reason"]))}
            for i, p in waiting]


class Decide(BaseModel):
    approve: bool
    approver: str = Field(min_length=1, max_length=60, pattern=r"\S")


@app.post("/approvals/{approval_id}", dependencies=[Depends(require_staff)])
def decide(approval_id: str, body: Decide):
    from src.shoppilot.agent import open_pause, resume
    with _threads_lock:
        waiting = _pending.pop(approval_id, None)       # taken out first, so it cannot be approved twice
        if waiting is None:
            raise HTTPException(404, "No such waiting request.")
        _threads[waiting["thread"]] = RUNNING
    try:
        out = resume(get_agent(), body.approve, body.approver.strip(), waiting["config"], waiting["interrupt_id"])
    except LookupError as e:                            # not the pause staff were shown: nothing was applied
        try:
            now = open_pause(get_agent(), waiting["config"])    # the pause that is open is listed in its place
        except Exception:
            log.exception("could not read the conversation")
            now = None                                  # the customer's next message lists it instead
        wait_for_staff(waiting["thread"], waiting["config"], now)
        raise HTTPException(409, "This request no longer matches the conversation; nothing was done. "
                                 "The request waiting now is in the list.") from e
    except Exception as e:
        log.exception("could not finish the decision")
        with _threads_lock:
            _pending[approval_id] = waiting
            _threads[waiting["thread"]] = approval_id
        raise HTTPException(503, "Could not finish; the request is still waiting.") from e
    wait_for_staff(waiting["thread"], waiting["config"], out)    # the reply may ask for another refund
    return {"approved": body.approve, "answer": out["answer"]}
