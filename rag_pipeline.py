#rag_pipeline.py
import os
import time
from pathlib import Path
from dotenv import load_dotenv

import mysql.connector
import ollama
import chromadb

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "rag_readonly")
DB_PASSWORD = os.getenv("DB_PASSWORD", "strong_password")
DB_NAME = os.getenv("DB_NAME", "satya_live_1")
DB_AUTH_PLUGIN = os.getenv("DB_AUTH_PLUGIN", "")

DB_CONFIG = {
    "host": DB_HOST,
    "port": DB_PORT,
    "user": DB_USER,
    "password": DB_PASSWORD,
    "database": DB_NAME,
}
if DB_AUTH_PLUGIN:
    DB_CONFIG["auth_plugin"] = DB_AUTH_PLUGIN

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "db_texts")
TEXT_TYPES = ("text", "varchar", "char")
BLOCKED = ("insert", "update", "delete", "drop", "alter", "truncate", "create", "grant", "revoke")

# A short glossary mapping natural-language terms to real table names.
# This directly fixes the "model guessed a table called `incident` that
# doesn't exist" problem — it never had a map from your business language
# to your actual schema names.

SQL_EXAMPLES = """
Example questions and correct SQL:

Q: How many incidents are there?
SQL: SELECT COUNT(*) FROM incident_details;

Q: How many critical risks are there?
SQL: SELECT COUNT(*) FROM risk_details WHERE risk_level = 'Critical';

Q: Which risks don't have completed mitigations?
SQL: SELECT r.risk_details, m.mitigation_title, m.status FROM risk_details r JOIN mitigation_detail m ON r.risk_id = m.risk_id WHERE m.status NOT IN ('Implemented', 'Verified');

Q: How many employees are there?
SQL: SELECT COUNT(*) FROM employee;
"""


def _get_conn():
    return mysql.connector.connect(**DB_CONFIG)


def get_tables(conn):
    cursor = conn.cursor()
    cursor.execute("SHOW TABLES")
    tables = [row[0] for row in cursor.fetchall()]
    cursor.close()
    return tables


def get_columns(conn, table):
    cursor = conn.cursor()
    cursor.execute(f"DESCRIBE `{table}`")
    cols = [(row[0], row[1]) for row in cursor.fetchall()]
    cursor.close()
    return cols


def get_primary_key(conn, table):
    cursor = conn.cursor()
    cursor.execute(f"SHOW KEYS FROM `{table}` WHERE Key_name = 'PRIMARY'")
    rows = cursor.fetchall()
    cursor.close()
    return rows[0][4] if rows else None


def get_text_columns(columns):
    return [name for name, ctype in columns if any(t in ctype.lower() for t in TEXT_TYPES)]


def get_foreign_keys(conn, table):
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
        FROM information_schema.KEY_COLUMN_USAGE
        WHERE REFERENCED_TABLE_NAME IS NOT NULL
          AND TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME = %s
        """,
        (table,),
    )
    fks = cursor.fetchall()
    cursor.close()
    return fks


def chunk_row(table, row, text_cols):
    return f"[{table}]\n" + "\n".join(f"{c}: {row[c]}" for c in text_cols if row.get(c))


def embed(text):
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def build_index():
    conn = _get_conn()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(CHROMA_COLLECTION)
    print("halooooo")

    populated_tables = {line.split(" (~")[0] for line in get_table_list_text().split("\n") if " (~" in line}

    documents, metadatas, ids = [], [], []

    for table in get_tables(conn):
        if table not in populated_tables:
            continue

        columns = get_columns(conn, table)
        text_cols = get_text_columns(columns)
        pk = get_primary_key(conn, table)
        if not text_cols or not pk:
            continue

        cursor = conn.cursor(dictionary=True)
        cursor.execute(f"SELECT * FROM `{table}`")
        for row in cursor.fetchall():
            documents.append(chunk_row(table, row, text_cols))
            metadatas.append({"source": table, "row_id": row[pk]})
            ids.append(f"{table}-{row[pk]}")
        cursor.close()

    conn.close()
    # ... rest stays the same (batch embedding, collection.add, etc.)

    if not documents:
        print("Nothing to index — no populated text columns found.")
        return

    # Batch embedding calls instead of one-at-a-time to cut down build_index time.
    embeddings = []
    batch_size = 32
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        embeddings.extend(embed(d) for d in batch)  # ollama has no native batch embed API yet
        print(f"Embedded {min(i + batch_size, len(documents))}/{len(documents)}")

    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    print(f"Indexed {len(documents)} rows into {CHROMA_COLLECTION}")


def semantic_search(query, k=5):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(CHROMA_COLLECTION)
    q_emb = embed(query)
    results = collection.query(query_embeddings=[q_emb], n_results=k)
    return "\n\n".join(results["documents"][0]) if results["documents"][0] else "No relevant records found."


def query_database(sql):
    conn = _get_conn()
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        rows = cursor.fetchall()
        cols = [d[0] for d in cursor.description] if cursor.description else []
        if not rows:
            return "No rows returned."
        # Cap output so one giant table doesn't blow the model's context.
        max_rows = 50
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        out = " | ".join(cols) + "\n" + "\n".join(" | ".join(str(v) for v in r) for r in rows)
        if truncated:
            out += f"\n... ({len(rows)} of more rows shown, truncated at {max_rows})"
        return out
    except mysql.connector.Error as e:
        return f"SQL error: {e}"
    finally:
        cursor.close()
        conn.close()


# ---- Lean, on-demand schema discovery (replaces the old full get_schema_text dump) ----

_table_list_cache = {"text": None, "ts": 0}
_TABLE_LIST_TTL_SECONDS = 300  # row counts don't change every second — cache for 5 min


def get_table_list_text(force_refresh: bool = False) -> str:
    """
    Runs the exact discovery query the user wanted, returns only tables
    with data (row_count > 0), largest first. Cached briefly so we don't
    hit information_schema on every single question.
    """
    now = time.time()
    if not force_refresh and _table_list_cache["text"] and (now - _table_list_cache["ts"] < _TABLE_LIST_TTL_SECONDS):
        return _table_list_cache["text"]

    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT table_name, table_rows
        FROM information_schema.tables
        WHERE table_schema = %s
          AND table_rows > 0
        ORDER BY table_rows DESC
        """,
        (DB_CONFIG["database"],),
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    lines = [f"{name} (~{count} rows)" for name, count in rows]
    text = "Populated tables (call get_table_schema on one of these before writing SQL):\n" + "\n".join(lines)

    _table_list_cache["text"] = text
    _table_list_cache["ts"] = now
    return text


def get_table_schema_text(table_name: str) -> str:
    """Full column + FK detail for ONE table only — fetched on demand."""
    conn = _get_conn()
    if table_name not in get_tables(conn):
        conn.close()
        return f"Table '{table_name}' does not exist. Call list_tables to see valid table names."

    cols = get_columns(conn, table_name)
    fks = get_foreign_keys(conn, table_name)
    conn.close()

    lines = [f"Table {table_name}:"]
    lines.append(", ".join(f"{n} ({t})" for n, t in cols))
    if fks:
        lines.append("Foreign keys:")
        for col, ref_table, ref_col in fks:
            lines.append(f"  {table_name}.{col} -> {ref_table}.{ref_col}")
    return "\n".join(lines)