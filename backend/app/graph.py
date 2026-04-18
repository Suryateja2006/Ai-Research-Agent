from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from .config import GEMINI_MODEL
from .tools import web_search


class SearchDecision(BaseModel):
    need_search: bool = Field(description="Whether the agent needs external information")
    search_query: str = Field(default="", description="A short query for web search")


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    needs_search: bool
    search_query: str
    search_results: str


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)


def planner_node(state: AgentState) -> dict:
    llm = _get_llm()
    decision_llm = llm.with_structured_output(SearchDecision)

    decision = decision_llm.invoke(
        [
            SystemMessage(
                content=(
                    "Decide if the user needs fresh or external information. "
                    "Use search for current events, factual lookups, or knowledge-heavy questions. "
                    "Return a short search query when search is needed."
                )
            ),
            *state["messages"],
        ]
    )

    return {
        "needs_search": decision.need_search,
        "search_query": decision.search_query,
    }


def search_node(state: AgentState) -> dict:
    query = state.get("search_query") or state["messages"][-1].content
    results = web_search(query)
    return {"search_results": results}


def response_node(state: AgentState) -> dict:
    llm = _get_llm()

    if state.get("needs_search") and state.get("search_results"):
        prompt = SystemMessage(
            content=(
                "Answer the user's question using the conversation context and the search results. "
                "Be concise and mention when the answer is based on live search."
            )
        )
        response = llm.invoke(
            [
                prompt,
                *state["messages"],
                HumanMessage(content=f"Search results:\n{state['search_results']}"),
            ]
        )
    else:
        prompt = SystemMessage(
            content=(
                "Answer the user's question directly using the conversation context. "
                "Keep the response short and clear."
            )
        )
        response = llm.invoke([prompt, *state["messages"]])

    return {"messages": [AIMessage(content=response.content)]}


def route_after_planner(state: AgentState) -> str:
    return "search" if state.get("needs_search") else "respond"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("search", search_node)
    graph.add_node("respond", response_node)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", route_after_planner, {"search": "search", "respond": "respond"})
    graph.add_edge("search", "respond")
    graph.add_edge("respond", END)

    return graph.compile(checkpointer=MemorySaver())
