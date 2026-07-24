#main.py
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from mcp_client import MCPOllamaClient

mcp_client: Optional[MCPOllamaClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mcp_client
    mcp_client = MCPOllamaClient()
    await mcp_client.connect()
    yield
    await mcp_client.close()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/ask")
async def ask_endpoint(data: dict):
    question = data.get("question")
    if not question:
        return {"message": "Error", "data": {"error": "'question' field is required"}}
    try:
        answer = await mcp_client.ask(question)
        return {"message": "Success", "data": {"answer": answer}}
    except Exception as e:
        return {"message": "Error", "data": {"error": str(e)}}


@app.post("/index")
async def index_endpoint(data: dict = {}):
    try:
        result = await mcp_client.rebuild_index()
        return {"message": "Success", "data": {"result": result}}
    except Exception as e:
        return {"message": "Error", "data": {"error": str(e)}}