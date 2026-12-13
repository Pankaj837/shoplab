"""Step 3.5 - a small team of agents writes the weekly report (LangGraph: parallel branches, then a loop).

           +-> sales analyst ----+
    START -+-> product analyst --+-> writer -> fact checker --(wrong numbers, once)--> writer
           +-> customer analyst -+                  |
                                                    +--> END

Analysts compute facts in code, and code writes every sentence that carries a number. The model writes only the suggested
action, with no numbers allowed (the digits inside a product's name are fine); if the second try still has one, the
suggestion is dropped. It used to write the bullets too, and once gave one customer group's revenue to another: every
number was real, so a number check could not see the mistake.

Run:  setup/py.sh -m src.shoppilot.team            (writes 3-shoppilot/reports/weekly_report.md)
"""
import json
import time
from datetime import date
from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from src.common.markdown import table
from src.common.paths import REPORT_DIRS
from src.shoppilot import facts


class ReportState(TypedDict, total=False):
    end: date
    sales: dict
    products: dict
    customers: dict
    draft: str
    problems: list
    attempts: int
    report: str


WRITE = ChatPromptTemplate.from_messages([
    ("system", "You advise the owner of a UK gift shop. Read the facts and write ONE sentence starting 'Suggested action:' "
               "that says what to do next week. Plain English. Write no numbers, amounts or percentages at all."),
    ("human", "Facts (JSON):\n{facts}\n{feedback}"),
])


def names_in(given: dict) -> list:
    """The product names of the week: the only places where the model may write digits (as in "3 TIER")."""
    return [r["product"] for key in ("top_products", "most_returned") for r in given["products"][key]]


def fact_lines(sf: dict, pf: dict, cf: dict) -> list:
    """The summary's sentences about countries, products and customers, written by code so no figure can be misplaced."""
    first, *rest = sf["top_countries"]
    def place(r):
        article = "the " if r["country"] in ("United Kingdom", "Netherlands", "USA") else ""
        return f"{article}{r['country']} (GBP {r['revenue_gbp']:,})"

    lines = [f"- Most revenue came from {place(first)}" + (f", then {', '.join(map(place, rest))}." if rest else ".")]
    best = ", ".join(f"{r['product']} (GBP {r['revenue_gbp']:,})" for r in pf["top_products"][:3])
    lines.append(f"- Best sellers by revenue: {best}.")
    people = f"- {cf['buying_customers']:,} customers bought, {cf['new_customers']:,} of them new."
    if cf["by_segment"]:
        top = cf["by_segment"][0]
        people += f" The {top['segment']} group brought the most: GBP {top['revenue_gbp']:,} from {top['customers']:,} customers."
    lines.append(people)
    return lines


def build_team(llm):
    def sales(s):
        return {"sales": facts.sales_facts(s["end"])}

    def products(s):
        return {"products": facts.product_facts(s["end"])}

    def customers(s):
        return {"customers": facts.customer_facts(s["end"])}

    def all_facts(s):
        return {"sales": s["sales"], "products": s["products"], "customers": s["customers"]}

    def writer(s):
        feedback = ""
        if s.get("problems"):
            feedback = f"Your last sentence had numbers in it: {', '.join(s['problems'])}. Write it again with none."
        given = all_facts(s)
        given["sales"] = {k: v for k, v in given["sales"].items() if not k.endswith("_pct")}
        draft = (WRITE | llm | StrOutputParser()).invoke({"facts": json.dumps(given, default=str), "feedback": feedback})
        return {"draft": draft, "attempts": s.get("attempts", 0) + 1}

    def checker(s):
        return {"problems": facts.unsupported_numbers(s["draft"], names_in(all_facts(s)))}

    def publish(s):
        return {"report": render(s)}

    g = StateGraph(ReportState)
    for name, fn in (("sales_analyst", sales), ("product_analyst", products), ("customer_analyst", customers),
                     ("writer", writer), ("fact_checker", checker), ("publish", publish)):
        g.add_node(name, fn)
    for analyst in ("sales_analyst", "product_analyst", "customer_analyst"):
        g.add_edge(START, analyst)
    g.add_edge(["sales_analyst", "product_analyst", "customer_analyst"], "writer")     # wait for all three
    g.add_edge("writer", "fact_checker")
    g.add_conditional_edges("fact_checker", lambda s: "writer" if s["problems"] and s["attempts"] < 2 else "publish",
                            ["writer", "publish"])
    g.add_edge("publish", END)
    return g.compile()


def change_words(pct) -> str:
    if pct is None:
        return "not comparable"
    if pct == 0:
        return "unchanged"
    return f"{'up' if pct > 0 else 'down'} {abs(pct)}%"


def revenue_line(sf: dict) -> str:
    return (f"- Revenue was GBP {sf['this_week']['revenue_gbp']:,}: {change_words(sf['revenue_change_vs_last_week_pct'])} on last week, "
            f"{change_words(sf['revenue_change_vs_last_year_pct'])} on the same week last year.")


def render(s) -> str:
    sf, pf, cf = s["sales"], s["products"], s["customers"]
    action = s["draft"].strip().lstrip("-* ") if not s["problems"] else (
        "_The suggested action was removed: it contained numbers, which only code may write "
        f"({', '.join(s['problems'])})._")
    rows = [{"period": n, **sf[k]} for n, k in (("this week", "this_week"), ("last week", "last_week"), ("same week last year", "same_week_last_year"))]
    parts = [f"# Weekly report: {sf['week_start']} to {sf['week_end']}", "",
             "*Historical data (UCI Online Retail II). Figures and sentences with numbers are written by code; only the suggested action is written by a local model.*", "",
             "## Summary", revenue_line(sf), *fact_lines(sf, pf, cf), "- " + action, "", "## Sales", table(rows), "",
             "## Top countries", table(sf["top_countries"]), "", "## Top products", table(pf["top_products"]), "",
             "## Most returned", table(pf["most_returned"]) if pf["most_returned"] else "No returns this week.", "",
             "## Customers", f"{cf['buying_customers']} customers bought; {cf['new_customers']} of them are new.", "",
             table(cf["by_segment"]) if cf["by_segment"] else ""]
    return "\n".join(parts)


def main():
    from src.shoppilot.llm import get_model
    t0 = time.time()
    out = build_team(get_model()).invoke({"end": facts.DEFAULT_END})
    path = REPORT_DIRS["shoppilot"] / "weekly_report.md"
    path.write_text(out["report"], encoding="utf-8")
    print(f"wrote {path} in {time.time() - t0:.0f}s, drafts: {out['attempts']}, unchecked numbers left: {out['problems']}")


if __name__ == "__main__":
    main()
