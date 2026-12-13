"""LLM gateway with LiteLLM: one call signature for every provider, automatic fallback, and a cost note per call.

The app asks for the alias "shop-chat". The router decides which real model serves it:
  local Ollama first; Groq (if GROQ_API_KEY is set) as the backup.
Run a demo (breaks the first model on purpose to show the fallback):  setup/py.sh -m src.shoppilot.gateway
"""
import os
import time

from src.shoppilot.llm import DEFAULT_OLLAMA_MODEL, OLLAMA_URL, load_env


def build_router(primary_model: str | None = None):
    from litellm import Router
    load_env()
    models = [
        {"model_name": "shop-chat", "litellm_params": {"model": f"ollama_chat/{primary_model or DEFAULT_OLLAMA_MODEL}", "api_base": OLLAMA_URL}},
        {"model_name": "shop-backup", "litellm_params": {"model": f"ollama_chat/{DEFAULT_OLLAMA_MODEL}", "api_base": OLLAMA_URL}},
    ]
    if os.environ.get("GROQ_API_KEY"):
        models[1] = {"model_name": "shop-backup", "litellm_params": {"model": "groq/llama-3.3-70b-versatile"}}
    return Router(model_list=models, fallbacks=[{"shop-chat": ["shop-backup"]}], num_retries=0, timeout=600)


def chat(router, text: str) -> dict:
    t0 = time.time()
    r = router.completion(model="shop-chat", messages=[{"role": "user", "content": text}], max_tokens=120, temperature=0)
    try:
        from litellm import completion_cost
        cost = float(completion_cost(completion_response=r))
    except Exception:
        cost = 0.0                                          # local models have no price
    return {"answer": r.choices[0].message.content, "served_by": r.model, "seconds": round(time.time() - t0, 1),
            "tokens": r.usage.total_tokens, "usd": cost}


def main():
    print("normal   :", chat(build_router(), "Say hello to a shop customer in one sentence."))
    print("fallback :", chat(build_router(primary_model="this-model-does-not-exist"), "Say hello in one sentence."))


if __name__ == "__main__":
    main()
