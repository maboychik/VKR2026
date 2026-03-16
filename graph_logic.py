"""
graph_logic.py
--------------
Defines the LangGraph StateGraph that drives the requirements-gathering loop
and SRS generation.

Flow diagram:
─────────────────────────────────────────────────────────────────
  [START]
     │
     ▼
 ┌─────────────────┐
 │ Interviewer_Node │  ◄──────────────────────────┐
 └────────┬────────┘                              │
          │  (question added to messages)          │
          ▼                                        │
     [User replies                                 │
      via Gradio UI]                               │
          │                                        │
          ▼                                        │
 ┌─────────────────┐                               │
 │  Analyzer_Node  │ ── "НЕДОСТАТОЧНО" ────────────┘
 └────────┬────────┘
          │ "ДОСТАТОЧНО"
          ▼
 ┌─────────────────┐
 │  Generator_Node │
 └────────┬────────┘
          │  (generated_artifact updated)
          ▼
       [END]
─────────────────────────────────────────────────────────────────

NOTE: In this MVP the graph is invoked once per user message.
      The Analyzer decides at each step whether to keep interviewing
      or to produce the final SRS document.
"""

from typing import TypedDict, Annotated, List
import operator

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END

from llm_client import interviewer_llm, generator_llm
from prompts import (
    INTERVIEWER_SYSTEM_PROMPT,
    ANALYZER_SYSTEM_PROMPT,
    GENERATOR_SYSTEM_PROMPT,
)

# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class State(TypedDict):
    """
    The shared state that travels through all graph nodes.

    Fields:
        messages          – Full conversation history (LangChain BaseMessage objects).
        artifact_type     – Currently selected artifact type (e.g. "Техническое задание").
        is_complete       – Flag set by Analyzer_Node; True → route to Generator.
        generated_artifact– The final Markdown SRS text produced by Generator_Node.
    """
    # Annotated with operator.add so that list updates are *appended*, not replaced.
    messages: Annotated[List[BaseMessage], operator.add]
    artifact_type: str
    is_complete: bool
    generated_artifact: str


# ---------------------------------------------------------------------------
# Helper: build a clean message list for LLM calls
# ---------------------------------------------------------------------------

def _build_prompt_messages(
    system_prompt: str,
    history: List[BaseMessage],
) -> List[BaseMessage]:
    """Prepend the system message to the existing conversation history."""
    return [SystemMessage(content=system_prompt)] + history


# ---------------------------------------------------------------------------
# Node 1 – Interviewer_Node
# ---------------------------------------------------------------------------

def interviewer_node(state: State) -> dict:
    history = state["messages"]

    # Gemini API требует хотя бы одно человеческое сообщение.
    # При первом запуске (пустая история) добавляем затравочное сообщение.
    if not history:
        history = [HumanMessage(content="Начни интервью. Поприветствуй меня и задай первый вопрос.")]

    prompt_messages = _build_prompt_messages(
        INTERVIEWER_SYSTEM_PROMPT,
        history,
    )
    response = interviewer_llm.invoke(prompt_messages)
    return {"messages": [AIMessage(content=response.content)]}


# ---------------------------------------------------------------------------
# Node 2 – Analyzer_Node  (acts as a conditional router)
# ---------------------------------------------------------------------------

def analyzer_node(state: State) -> dict:
    """
    Evaluates whether enough information has been gathered for a basic SRS.

    The LLM is instructed to respond with a single word:
      "ДОСТАТОЧНО"   → set is_complete = True  → route to Generator_Node
      "НЕДОСТАТОЧНО" → set is_complete = False → route to Interviewer_Node

    This node does NOT modify `messages`; it only toggles `is_complete`.
    """
    prompt_messages = _build_prompt_messages(
        ANALYZER_SYSTEM_PROMPT,
        state["messages"],
    )

    response = generator_llm.invoke(prompt_messages)   # low-temp for consistency
    verdict = response.content.strip().upper()

    # Robust check: accept any response that *contains* the keyword
    is_complete = "ДОСТАТОЧНО" in verdict and "НЕ" not in verdict

    return {"is_complete": is_complete}


# ---------------------------------------------------------------------------
# Node 3 – Generator_Node
# ---------------------------------------------------------------------------

def generator_node(state: State) -> dict:
    """
    Uses the full conversation history to produce a structured SRS in Markdown.
    The result is stored in `generated_artifact`.
    """
    prompt_messages = _build_prompt_messages(
        GENERATOR_SYSTEM_PROMPT,
        state["messages"],
    )

    response = generator_llm.invoke(prompt_messages)

    return {"generated_artifact": response.content}


# ---------------------------------------------------------------------------
# Conditional edge logic
# ---------------------------------------------------------------------------

def should_generate(state: State) -> str:
    """
    Router function used as the conditional edge out of Analyzer_Node.

    Returns:
        "Generator_Node"  – if is_complete is True
        "Interviewer_Node"– otherwise (keep collecting requirements)
    """
    if state.get("is_complete", False):
        return "Generator_Node"
    return "Interviewer_Node"


# ---------------------------------------------------------------------------
# Build and compile the StateGraph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Constructs, wires up, and compiles the LangGraph StateGraph.

    Graph structure:
      START → Interviewer_Node
      Interviewer_Node → Analyzer_Node          (always, after user reply)
      Analyzer_Node   → Generator_Node          (if ДОСТАТОЧНО)
      Analyzer_Node   → Interviewer_Node        (if НЕДОСТАТОЧНО)
      Generator_Node  → END
    """
    workflow = StateGraph(State)

    # Register nodes
    workflow.add_node("Interviewer_Node", interviewer_node)
    workflow.add_node("Analyzer_Node",    analyzer_node)
    workflow.add_node("Generator_Node",   generator_node)

    # Entry point: always start with the interviewer
    workflow.set_entry_point("Interviewer_Node")

    # After the interviewer speaks, always pass through the analyzer
    # to decide whether to continue or generate.
    workflow.add_edge("Interviewer_Node", "Analyzer_Node")

    # Conditional routing out of the analyzer
    workflow.add_conditional_edges(
        "Analyzer_Node",
        should_generate,
        {
            "Generator_Node":   "Generator_Node",
            "Interviewer_Node": "Interviewer_Node",
        },
    )

    # The generator is a terminal node
    workflow.add_edge("Generator_Node", END)

    return workflow.compile()


# Compiled graph – imported by app.py
graph = build_graph()
