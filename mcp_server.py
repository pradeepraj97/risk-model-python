#mcp_server.py
from mcp.server.fastmcp import FastMCP

import rag_pipeline as rag

mcp = FastMCP("risk-register-rag")


@mcp.tool()
def list_tables() -> str:
    """Returns only populated tables (row count > 0) with approximate row counts, plus a glossary mapping common terms to table names. Always call this first if you don't already know which table to use."""
    try:
        return rag.get_table_list_text()
    except Exception as e:
        return f"list_tables failed: {e}"


@mcp.tool()
def get_table_schema(table_name: str) -> str:
    """Returns column names/types and foreign keys for ONE specific table. Call this before writing SQL against a table you haven't inspected yet."""
    try:
        return rag.get_table_schema_text(table_name)
    except Exception as e:
        return f"get_table_schema failed: {e}"


@mcp.tool()
def query_database(sql: str) -> str:
    """Executes a read-only SQL SELECT query against the database. Results are capped at 50 rows."""
    try:
        return rag.query_database(sql)
    except Exception as e:
        return f"query_database failed: {e}"


@mcp.tool()
def semantic_search(query: str) -> str:
    """Meaning-based search over risk/mitigation descriptions and notes for open-ended questions."""
    try:
        return rag.semantic_search(query)
    except Exception as e:
        return f"semantic_search failed: {e}"


@mcp.tool()
def build_index() -> str:
    """Rebuilds the vector index from the current MySQL data. Can take a while on large tables."""
    try:
        rag.build_index()
        return "Index rebuilt."
    except Exception as e:
        return f"build_index failed: {e}"


if __name__ == "__main__":
    mcp.run(transport="stdio")