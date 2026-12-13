"""The weekly note again, built with CrewAI (agents with roles, goals and tasks), to compare with the LangGraph team.

Runs in its own environment, because CrewAI pins different library versions:  setup/crew.sh
Only the standard-library module `facts` is shared with the rest of the project.
"""
import json
import os

# switch CrewAI's usage reporting off before it is imported
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool

from src.common.paths import REPORT_DIRS
from src.shoppilot import facts

MODEL = os.environ.get("SHOPPILOT_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
CALLS = []


def figures() -> dict:
    sales = {k: v for k, v in facts.sales_facts().items() if not k.endswith("_pct")}
    # code does the subtraction: in the first run the model got all three differences wrong
    now, before = sales["this_week"], sales["last_week"]
    sales["change_on_last_week"] = {k: f"{'up' if now[k] >= before[k] else 'down'} {abs(now[k] - before[k])}" for k in now}
    # shares too: asked to summarise, the model worked out "UK share of revenue" by itself and garbled it ("90.-4%")
    sales["top_countries"] = [{**c, "share_of_this_week_pct": round(100 * c["revenue_gbp"] / now["revenue_gbp"], 1)}
                              for c in sales["top_countries"]]
    return {"sales": sales, "products": facts.product_facts(), "customers": facts.customer_facts()}


@tool("weekly_figures")
def weekly_figures() -> str:
    """Checked sales, product and customer figures for the last full week in the shop's data."""
    CALLS.append("weekly_figures")
    return json.dumps(figures(), default=str)


def build_crew(llm) -> Crew:
    common = {"llm": llm, "allow_delegation": False, "max_iter": 4, "verbose": False}
    analyst = Agent(role="Sales analyst", goal="Report the week's figures exactly as the tool gives them",
                    backstory="You never guess a number.", tools=[weekly_figures], **common)
    writer = Agent(role="Writer", goal="Turn figures into a short note for the shop manager",
                   backstory="You write plain English and copy numbers exactly.", **common)
    editor = Agent(role="Editor", goal="Remove anything the analyst did not report",
                   backstory="You are strict and brief.", **common)
    analyse = Task(description="Call weekly_figures once. List the most important figures.",
                   expected_output="A short list of figures copied from the tool.", agent=analyst)
    write = Task(description="Write 4 short bullet points from the analyst's figures, then one 'Suggested action:' line. "
                             "Copy numbers exactly. Never calculate a new number or percentage yourself.",
                 expected_output="4 bullets and one suggested action.", agent=writer, context=[analyse])
    edit = Task(description="Check the note against the figures. Return the corrected note only.",
                expected_output="The final note.", agent=editor, context=[analyse, write])
    return Crew(agents=[analyst, writer, editor], tasks=[analyse, write, edit], process=Process.sequential, verbose=False)


def main():
    llm = LLM(model=f"ollama/{MODEL}", base_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"), temperature=0.0)
    note = str(build_crew(llm).kickoff()).strip()
    bad = facts.unsupported_numbers(note, figures())
    status = "all numbers found in the data" if not bad else f"NOT VERIFIED, numbers not in the data: {', '.join(map(str, bad))}"
    if not CALLS:
        status = "NOT VERIFIED: the analyst never called the data tool"
    path = REPORT_DIRS["shoppilot"] / "crew_note.md"
    path.write_text(f"# Weekly note (CrewAI)\n\nCheck: {status}.\n\n{note}\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
