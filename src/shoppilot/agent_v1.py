"""The same assistant built the LangChain v1 way: create_agent + middleware instead of a hand-drawn graph.

Middleware used: PII redaction, call limits (cost control), summarising long chats, model fallback.
Compare with agent.py: less code, less control. agent.py stays the main agent because the refund
approval and the input guard are easier to see and test as explicit graph nodes.
"""
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
)
from langgraph.checkpoint.memory import InMemorySaver

from src.shoppilot.agent import RULES, SYSTEM
from src.shoppilot.tools import tools_for


def build_v1_agent(llm, role="customer", fallbacks=(), tools=None, checkpointer=None):
    middleware = [
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("credit_card", strategy="redact", apply_to_input=True),
        ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=6),
        ToolCallLimitMiddleware(tool_name="web_search", run_limit=2),
        SummarizationMiddleware(llm, trigger=("messages", 30), keep=("messages", 10)),
    ]
    if fallbacks:
        middleware.append(ModelFallbackMiddleware(*fallbacks))
    return create_agent(llm, tools=tools if tools is not None else tools_for(role, llm),
                        system_prompt=SYSTEM[role] + RULES, middleware=middleware,
                        checkpointer=checkpointer or InMemorySaver())
