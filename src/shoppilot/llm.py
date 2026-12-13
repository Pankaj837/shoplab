"""One place that decides which language model answers, and records what each call cost.

"Gateway" idea: the rest of the code asks for a model by purpose; here we pick the first provider that is
available, keep a fallback list, and write every call (provider, tokens, seconds) to a log file.
Keys are read from environment variables or the project's .env file, never from code.

Providers: ollama (local, default, free), groq and nim (free tiers, only if you add a key), openai and bedrock (PAID:
refused unless ALLOW_PAID_SERVICES=yes). 'scripted' is for tests.
"""
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.common.paths import REPORT_DIRS, ROOT, STATE

USAGE_LOG = (STATE / "usage.jsonl") if os.environ.get("GP_STATE_DIR") else REPORT_DIRS["shoppilot"] / "usage.jsonl"
STANDARD_OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"          # the model all measured results in the docs were made with
DEFAULT_OLLAMA_MODEL = os.environ.get("SHOPPILOT_MODEL", STANDARD_OLLAMA_MODEL)
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL

# Price per million tokens in USD (input, output). Local models cost nothing. Check provider pages before relying on these.
PRICES = {"ollama": (0.0, 0.0), "groq": (0.59, 0.79), "nim": (0.0, 0.0), "openai": (0.15, 0.60), "bedrock": (1.0, 5.0)}
PAID = {"openai", "bedrock"}


def load_env():
    """Reads KEY=value lines from great-project/.env into os.environ (without overriding real variables)."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class UsageLogger(BaseCallbackHandler):
    """Writes one JSON line per model call and stops runs that exceed a token budget."""

    raise_error = True          # without this LangChain only logs an exception from a callback and carries on

    def __init__(self, provider: str, token_budget: Optional[int] = None, path: Path = USAGE_LOG):
        self.provider, self.token_budget, self.path = provider, token_budget, path
        self.total_tokens = 0
        self._start: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._start[run_id] = time.time()

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._start[run_id] = time.time()

    def on_llm_end(self, response, *, run_id, **kwargs):
        secs = time.time() - self._start.pop(run_id, time.time())
        usage = {}
        for gen in response.generations:
            for g in gen:
                msg = getattr(g, "message", None)
                usage = getattr(msg, "usage_metadata", None) or usage
        tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        self.total_tokens += tin + tout
        pin, pout = PRICES.get(self.provider, (0, 0))
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "provider": self.provider, "input_tokens": tin,
               "output_tokens": tout, "seconds": round(secs, 2), "usd": round((tin * pin + tout * pout) / 1e6, 6)}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass                                    # never fail a request because the log cannot be written
        if self.token_budget and self.total_tokens > self.token_budget:
            raise RuntimeError(f"Token budget of {self.token_budget} exceeded.")


class ScriptedChatModel(BaseChatModel):
    """A fake model that replays prepared AIMessages. Lets tests check agent logic without a real model."""
    script: list = []
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        msg = self.script.pop(0) if self.script else AIMessage(content="(script finished)")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def paid_allowed() -> bool:
    """Nothing that bills a card runs unless you switch this on yourself. A key lying around is not enough."""
    return os.environ.get("ALLOW_PAID_SERVICES", "").strip().lower() == "yes"


def available_providers() -> list[str]:
    load_env()
    found = []
    try:
        import urllib.request
        if OLLAMA_URL.startswith(("http://", "https://")):          # never file:// or other schemes
            urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=1.5)  # nosec B310
            found.append("ollama")
    except Exception:  # nosec B110
        # no local server running is a normal answer, not an error
        pass
    for name, var in (("groq", "GROQ_API_KEY"), ("nim", "NVIDIA_API_KEY"), ("openai", "OPENAI_API_KEY"), ("bedrock", "BEDROCK_MODEL_ID")):
        if os.environ.get(var) and (name not in PAID or paid_allowed()):
            found.append(name)
    return found


def build(provider: str, model: Optional[str] = None, temperature: float = 0.0, token_budget: Optional[int] = None) -> BaseChatModel:
    if provider in PAID and not paid_allowed():
        raise RuntimeError(f"{provider} costs money. Set ALLOW_PAID_SERVICES=yes only if you accept the bill.")
    cb = [UsageLogger(provider, token_budget)]
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model or DEFAULT_OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=temperature,
                          num_ctx=8192, callbacks=cb)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model or "llama-3.3-70b-versatile", temperature=temperature, callbacks=cb)
    if provider == "nim":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        return ChatNVIDIA(model=model or "meta/llama-3.1-8b-instruct", temperature=temperature, callbacks=cb)
    if provider == "openai":
        from langchain_openai import ChatOpenAI  # pip install langchain-openai (not installed by default)
        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature, callbacks=cb)
    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse  # pip install langchain-aws; AWS sign-in from `aws configure`
        return ChatBedrockConverse(model=model or os.environ["BEDROCK_MODEL_ID"], temperature=temperature, callbacks=cb)
    raise ValueError(f"Unknown provider {provider!r}")


def get_model(prefer: Optional[list[str]] = None, **kw) -> BaseChatModel:
    """First available provider from the preference list (default: local first; paid ones only if switched on)."""
    order = prefer or ["ollama", "groq", "nim", "openai", "bedrock"]
    have = available_providers()
    for p in order:
        if p in have:
            return build(p, **kw)
    raise RuntimeError("No language model available. Start Ollama (setup/start-ollama.sh) or add an API key to .env.")


def fallback_models(primary: str, **kw) -> list[BaseChatModel]:
    """Other available providers, used by ModelFallbackMiddleware if the primary one errors."""
    return [build(p, **kw) for p in available_providers() if p != primary]
