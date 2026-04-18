from __future__ import annotations

from typing import Any
import os

import requests


TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def web_search(query: str, max_results: int = 3) -> str:
    """Run a small web search using Tavily when an API key is available."""

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return (
            "Search is not available because TAVILY_API_KEY is missing. "
            "Set it in your environment to enable live web search."
        )

    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False,
    }

    response = requests.post(TAVILY_SEARCH_URL, json=payload, timeout=20)
    response.raise_for_status()
    data = response.json()

    results = data.get("results", [])
    if not results:
        return "No search results were returned."

    lines = [f"Search results for: {query}"]
    for index, item in enumerate(results[:max_results], start=1):
        title = item.get("title", "Untitled")
        url = item.get("url", "")
        snippet = item.get("content", "")
        lines.append(f"{index}. {title}\n   {snippet}\n   {url}")

    return "\n".join(lines)
