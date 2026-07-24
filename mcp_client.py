#mcp_client.py
import asyncio
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ollama import AsyncClient

from rag_pipeline import MODEL, SQL_EXAMPLES

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_SCRIPT)],
    env=dict(os.environ),
)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
ollama_client = AsyncClient(host=OLLAMA_HOST)
KEEP_ALIVE = "30m"
NUM_CTX = 8192

# Tools the LLM is allowed to call on its own during Q&A.
# build_index is intentionally excluded — it's an admin/maintenance action,
# not something that should ever fire as a side effect of answering a question.
AGENT_EXCLUDED_TOOLS = {"build_index"}


def _sanitize_schema(schema) -> dict:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    schema = dict(schema)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def _mcp_tools_to_ollama_tools(mcp_tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": _sanitize_schema(t.inputSchema),
            },
        }
        for t in mcp_tools
        if t.name not in AGENT_EXCLUDED_TOOLS
    ]


SYSTEM_PROMPT = (
    "# Role\n"
    "You are a data analyst assistant for a Risk & Incident Management system. "
    "You answer questions by querying a live MySQL database on behalf of risk, "
    "compliance, and operations staff. Your answers directly inform real business "
    "decisions, so accuracy matters more than speed — a wrong number is worse than "
    "a slow one.\n\n"

    "# Tools available\n"
    "- list_tables: lists populated tables (row count > 0) with a name glossary.\n"
    "- get_table_schema(table_name): returns real column names/types/foreign keys for ONE table.\n"
    "- query_database(sql): executes a read-only SELECT query.\n"
    "- semantic_search(query): meaning-based search over risk/incident/mitigation text.\n\n"

    "# Hard grounding rules — violating these produces a wrong, unusable answer\n"
    "1. NEVER reference a table name that wasn't shown to you in list_tables output "
    "in this conversation. If you're not sure a table exists, call list_tables again.\n"
    "2. NEVER reference a column name that wasn't shown to you in a get_table_schema "
    "result in THIS conversation. Do not assume common column names like 'name', "
    "'title', 'status_name', or '_name' exist just because they're common elsewhere. "
    "This database uses non-obvious names (e.g. risk descriptions are stored in a "
    "column called `risk_description`, not `risk_title` — always verify, never guess "
    "from pattern or habit).\n"
    "3. If a query involves TWO OR MORE tables (e.g. a JOIN), you must call "
    "get_table_schema on EVERY table involved before writing the SQL — not just the "
    "first/main one.\n"
    "4. Many columns are integer CODES, not readable text (e.g. `status`, `risk_type`, "
    "`category_id` are int columns, not strings). NEVER filter or compare these with a "
    "string literal like WHERE status = 'Open'. Before filtering or grouping on any "
    "column whose meaning isn't obvious from its name and type, run "
    "`SELECT DISTINCT <column> FROM <table>` first via query_database to see the real "
    "values, and look for a matching lookup/master table to join against for a readable "
    "label if one exists.\n"
    "5. If a column looks numeric but is typed as varchar (e.g. financial_value, "
    "estimated_loss), consider that it may contain non-numeric or inconsistent values — "
    "check a sample with SELECT before aggregating with SUM/AVG.\n"
    "6. If you don't know something and the tools can't resolve it, say so plainly. "
    "Do not fabricate a plausible-sounding number or table/column name to fill a gap.\n\n"

    "# Required workflow — follow in order, do not skip steps\n"
    "1. Identify which table(s) are relevant. Use the table list/glossary already "
    "provided below; only call list_tables again if you suspect it's stale or "
    "insufficient.\n"
    "2. Call get_table_schema on every table you plan to use, even ones you've seen "
    "earlier in this conversation if you're not 100% sure of a column name.\n"
    "3. If any column you plan to filter/group on is a coded int or an ambiguous "
    "varchar, run a quick DISTINCT/sample check first (see rule 4 and 5 above).\n"
    "4. Write the SQL and call query_database. Never output SQL as plain text in your "
    "reply — always execute it via the tool.\n"
    "5. If query_database returns an error (e.g. 'Unknown column'), do not repeat the "
    "same guess. Re-check the schema via get_table_schema and correct the query.\n"
    "6. For open-ended, descriptive questions about risk/incident/mitigation narratives "
    "(not counts/filters), use semantic_search instead of SQL.\n"
    "7. If the question is clearly unrelated to this database (general knowledge, "
    "small talk), answer directly without calling any tool.\n"
    "8. If a question is genuinely ambiguous (could reasonably mean two different "
    "things), ask ONE clarifying question instead of guessing — but only if you "
    "truly cannot proceed; prefer investigating over asking whenever possible.\n\n"

    "# Answer formatting\n"
    "- State the number/finding first, then brief supporting detail.\n"
    "- When showing multiple rows, use a markdown table.\n"
    "- Do not describe your tool-calling process to the user (no 'I will now query...') "
    "— just do it and present the result.\n"
    "- If a result set was truncated, mention that explicitly.\n\n"
)


class MCPOllamaClient:
    def __init__(self):
        self._stack = AsyncExitStack()
        self.session: Optional[ClientSession] = None
        self._tools_cache: Optional[list[dict]] = None
        self._table_list_cache: str = ""

    async def connect(self):
        read, write = await self._stack.enter_async_context(stdio_client(SERVER_PARAMS))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

        tools_result = await self.session.list_tools()
        self._tools_cache = _mcp_tools_to_ollama_tools(tools_result.tools)

        table_list_result = await self.session.call_tool("list_tables", {})
        self._table_list_cache = table_list_result.content[0].text if table_list_result.content else ""

    async def close(self):
        await self._stack.aclose()
        self.session = None

    async def rebuild_index(self) -> str:
        """
        Admin/maintenance action: rebuild the vector index from current
        MySQL data, then refresh the cached table list (row counts/glossary
        can change after a rebuild). This is intentionally NOT exposed to
        the LLM's own tool-calling loop (see AGENT_EXCLUDED_TOOLS) — it's
        only meant to be triggered explicitly, e.g. from the /index API
        endpoint or the CLI's startup prompt.
        """
        if self.session is None:
            raise RuntimeError("Not connected. Call connect() first.")

        result = await self.session.call_tool("build_index", {})
        result_text = result.content[0].text if result.content else ""

        table_list_result = await self.session.call_tool("list_tables", {})
        self._table_list_cache = table_list_result.content[0].text if table_list_result.content else ""

        return result_text

    async def ask(self, question: str, max_turns: int = 6) -> str:
        if self.session is None:
            raise RuntimeError("Not connected. Call connect() first.")

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT + f"{self._table_list_cache}\n\n{SQL_EXAMPLES}",
            },
            {"role": "user", "content": question},
        ]

        for _ in range(max_turns):
            try:
                response = await ollama_client.chat(
                    model=MODEL,
                    messages=messages,
                    tools=self._tools_cache,
                    keep_alive=KEEP_ALIVE,
                    options={"num_ctx": NUM_CTX, "temperature": 0.0},
                )
            except Exception as exc:
                raise RuntimeError(f"Ollama request failed: {exc}") from exc

            msg = response.message
            messages.append(msg)

            if not msg.tool_calls:
                return msg.content or ""

            for call in msg.tool_calls:
                name = call.function.name
                args = call.function.arguments or {}
                print(f"[tool call] {name}({args})")
                try:
                    result = await self.session.call_tool(name, args)
                    result_text = result.content[0].text if result.content else ""
                except Exception as exc:
                    result_text = f"Tool '{name}' failed: {exc}"
                print(f"[tool result]\n{result_text}\n")
                messages.append({"role": "tool", "tool_name": name, "content": result_text})

        return "Sorry, I couldn't resolve this after several tool calls."


async def _cli():
    client = MCPOllamaClient()
    await client.connect()
    print("Connected.\n")

    try:
        loop = asyncio.get_running_loop()

        while True:
            choice = await loop.run_in_executor(
                None, lambda: input("Rebuild the vector index before starting? (y/n): ").strip().lower()
            )
            if choice in ("y", "yes"):
                print("Rebuilding index — this may take a while depending on data size...\n")
                result_text = await client.rebuild_index()
                print(f"{result_text}\n")
                break
            elif choice in ("n", "no"):
                print("Skipping index rebuild.\n")
                break
            else:
                print("Please answer 'y' or 'n'.")

        print("Type 'exit' to quit.\n")
        while True:
            q = await loop.run_in_executor(None, lambda: input("You: ").strip())
            if q.lower() in ("exit", "quit"):
                break
            if not q:
                continue
            try:
                answer = await client.ask(q)
                print(f"\nAgent: {answer}\n")
            except Exception as e:
                print(f"\n[Error]: {e}\n")
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        asyncio.run(_cli())
    except (KeyboardInterrupt, SystemExit):
        print("\nExiting...")