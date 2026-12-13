"""A "deep agent": a planner with a to-do list, sub-agents, a skill file, long-term notes and a sandboxed folder.

The folder 3-shoppilot/deep_workspace is the only place it can read or write (virtual filesystem).
Run:  setup/py.sh -m src.shoppilot.deep "Prepare a short note on last week's sales and the return rules"
A 4B local model forgets to save the note unless the task says so, so main() adds that sentence; a larger model (add a key to .env) should do better.
"""
import sys

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.tools import tool

from src.common.paths import ROOT
from src.shoppilot import facts
from src.shoppilot.tools import sales_sql, search_policy

WORKSPACE = ROOT / "3-shoppilot" / "deep_workspace"


@tool
def last_week_facts() -> str:
    """Checked sales, product and customer figures for the last full week in the data."""
    return str({"sales": facts.sales_facts(), "products": facts.product_facts(), "customers": facts.customer_facts()})


SUBAGENTS = [
    {"name": "policy-expert", "description": "Answers questions about shop rules (returns, delivery, payment).",
     "system_prompt": "Use search_policy and answer with the page name in brackets.", "tools": [search_policy]},
    {"name": "data-analyst", "description": "Gets sales figures from the database.",
     "system_prompt": "Use last_week_facts or sales_sql. Report numbers exactly as returned.", "tools": [last_week_facts, sales_sql]},
]


def build_deep_agent(llm, workspace=WORKSPACE):
    return create_deep_agent(
        model=llm,
        tools=[last_week_facts, search_policy],
        system_prompt="You are the shop manager's assistant. Plan first, hand work to sub-agents, "
                      "then write the result to /notes/result.md.",
        subagents=SUBAGENTS,
        skills=["/skills/"],
        memory=["/AGENTS.md"],
        backend=FilesystemBackend(root_dir=str(workspace), virtual_mode=True),
    )


DATA_TOOLS = {"last_week_facts", "search_policy", "sales_sql", "task"}     # not read_file: it could echo the note back
WARNING = "> NOT VERIFIED: these numbers are not in any tool result: {}. Do not use this note.\n\n"


def check_note(messages, note) -> list:
    """Marks the note if it states numbers that no data tool returned (a small model may write before it has read)."""
    sources = [str(m.content) for m in messages if m.type == "human" or (m.type == "tool" and m.name in DATA_TOOLS)]
    text = note.read_text(encoding="utf-8")
    bad = facts.unsupported_numbers(text, sources)
    if bad:
        note.write_text(WARNING.format(", ".join(map(str, bad))) + text, encoding="utf-8")
    return bad


def main():
    from src.shoppilot.llm import get_model
    task = sys.argv[1] if len(sys.argv) > 1 else "Write a short note on last week's sales and the rule for returns."
    note = WORKSPACE / "notes" / "result.md"
    note.unlink(missing_ok=True)                    # so an old note is never mistaken for this run's
    task += "\nWhen you have the facts, save the final note with write_file to /notes/result.md and say when it is saved."   # a 4B model forgets otherwise
    out = build_deep_agent(get_model()).invoke({"messages": [{"role": "user", "content": task}]},
                                               {"recursion_limit": 60})
    calls = [c["name"] for m in out["messages"] if getattr(m, "tool_calls", None) for c in m.tool_calls]
    print("tool calls:", calls)
    print(out["messages"][-1].content)
    print("note written:", note.exists())
    if note.exists():
        print("numbers not supported by any tool result:", check_note(out["messages"], note))


if __name__ == "__main__":
    main()
