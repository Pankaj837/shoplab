"""Step 3.6 - the store's tools as an MCP server, so any MCP client (assistant or editor) can use them.

All tools are read-only: there is deliberately no refund tool here.
Start (stdio):  setup/mcp.sh
Client command from Windows:  wsl -e bash <path to great-project>/setup/mcp.sh   (see 3-shoppilot/mcp-config.example.json)
"""
import json

from mcp.server.mcpserver import MCPServer

from src.shoppilot.safe_sql import run_readonly_sql

server = MCPServer("shoppilot", instructions="Read-only tools for a demo gift shop (historical UCI Online Retail II data).")


@server.tool()
def search_policy(question: str) -> str:
    """Search the shop's help pages (returns, delivery, payment, care, privacy)."""
    from src.shoppilot.rag import default_searcher
    return "\n\n".join(f"[{d.metadata['doc']}] {d.page_content}" for d in default_searcher().search(question, 3))


@server.tool()
def find_products(words: str) -> str:
    """Find products by words in their name."""
    from src.storebrain.serving import find_product
    return json.dumps(find_product(words))


@server.tool()
def recommend_products(stock_code: str, n: int = 5) -> str:
    """Products often bought together with this product code."""
    from src.storebrain.serving import recommend
    return json.dumps(recommend(stock_code, max(1, min(n, 20))))


@server.tool()
def customer_insights(customer_id: int) -> str:
    """Orders, segment, churn risk and expected spend of one customer (model estimates)."""
    from src.storebrain.serving import customer_profile
    return json.dumps(customer_profile(customer_id), default=str)


@server.tool()
def sales_sql(query: str) -> str:
    """One read-only SQLite SELECT over: sales, returns, products, customers, customer_segments, segment_summary."""
    try:
        return json.dumps(run_readonly_sql(query), default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})


@server.tool()
def review_sentiment(review: str) -> str:
    """Is this product review positive or negative?"""
    from src.reviewlens.serving import sentiment
    return json.dumps(sentiment(review))


if __name__ == "__main__":
    server.run("stdio")
