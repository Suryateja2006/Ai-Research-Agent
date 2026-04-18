# Backend

A small LangGraph + FastAPI backend that routes user questions through a planner, optionally calls a web search tool, and keeps conversation state per session.

This version uses the Gemini API through LangChain's Google Generative AI wrapper.

## Run

1. Copy `.env.example` to `.env` and fill in your Gemini and search API keys.
2. Use a Gemini model that supports `generateContent`, such as `gemini-2.0-flash`.
3. Install dependencies from `requirements.txt`.
4. Start the server:

```bash
uvicorn app.main:app --reload
```

## API

- `POST /ask` is the primary endpoint.
- `POST /chat` is kept as an alias for compatibility.
