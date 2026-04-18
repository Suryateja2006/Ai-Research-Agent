from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DEFAULT_SESSION_ID
from app.graph import build_graph
from app.schemas import ChatRequest, ChatResponse

app = FastAPI(title="LangGraph Tool-Augmented Agent", version="1.0.0")
agent = build_graph()


def _is_quota_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "resource_exhausted" in message or "quota" in message or "429" in message


@app.get("/")
def health_check() -> dict:
    return {"status": "ok"}


def _handle_chat(request: ChatRequest) -> ChatResponse:
    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"configurable": {"thread_id": request.session_id or DEFAULT_SESSION_ID}},
        )
    except Exception as exc:
        if _is_quota_error(exc):
            raise HTTPException(
                status_code=429,
                detail=(
                    "Gemini API quota was exceeded or billing is not enabled for this key. "
                    "Enable billing or use a key with available quota, then try again."
                ),
            ) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    answer = result["messages"][-1].content
    used_tool = bool(result.get("search_results"))

    return ChatResponse(
        answer=answer,
        session_id=request.session_id or DEFAULT_SESSION_ID,
        used_tool=used_tool,
    )


@app.post("/ask", response_model=ChatResponse)
def ask(request: ChatRequest) -> ChatResponse:
    return _handle_chat(request)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return _handle_chat(request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
