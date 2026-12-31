"""
The core Agentic RAG workflow, built with LangGraph.

Flow:
  rewrite_query -> retrieve (hybrid) -> rerank -> evaluate_context
     -> [insufficient & retries left] -> web_fallback -> rerank -> evaluate_context (loop)
     -> [sufficient] -> generate_answer -> verify_citations -> check_groundedness
     -> check_hallucination -> [fail] -> regenerate (once) -> finalize

Each node is a plain function operating on a shared TypedDict state,
which is what makes this explicit and debuggable versus a black-box
agent loop.
"""
from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.config.settings import settings
from app.evaluators.citation import extract_cited_chunk_ids, verify_citations
from app.evaluators.context_quality import evaluate_context_sufficiency
from app.evaluators.groundedness import check_groundedness
from app.evaluators.hallucination import detect_hallucination
from app.generators.answer_generator import generate_answer
from app.generators.llm_client import generate
from app.prompts.templates import QUERY_REWRITE_PROMPT
from app.rerankers.cross_encoder import rerank
from app.retrievers.hybrid import hybrid_search
from app.retrievers.web_search import web_fallback_search


class RagState(TypedDict, total=False):
    question: str
    history: str
    rewritten_query: str
    candidates: list[dict]
    reranked: list[dict]
    context_score: float
    retries: int
    used_web_fallback: bool
    answer: str
    citations: list[dict]
    groundedness_score: float
    hallucination: dict
    regenerated: bool


def rewrite_query(state: RagState) -> RagState:
    prompt = QUERY_REWRITE_PROMPT.format(history=state["history"], question=state["question"])
    rewritten = generate(prompt, temperature=0.0)
    state["rewritten_query"] = rewritten or state["question"]
    return state


def retrieve(state: RagState) -> RagState:
    hits = hybrid_search(state["rewritten_query"])
    state["candidates"] = hits
    return state


def rerank_candidates(state: RagState) -> RagState:
    top = rerank(state["rewritten_query"], state["candidates"], settings.top_k_reranked)
    state["reranked"] = top
    return state


def evaluate_context(state: RagState) -> RagState:
    score, _missing = evaluate_context_sufficiency(state["rewritten_query"], state["reranked"])
    state["context_score"] = score
    return state


def route_after_context(state: RagState) -> str:
    if state["context_score"] >= settings.min_context_score:
        return "generate"
    if state["retries"] < settings.max_retrieval_retries:
        return "web_fallback"
    return "generate"  # give up retrying, answer with best-effort context (will likely say "not found")


def web_fallback(state: RagState) -> RagState:
    state["retries"] += 1
    state["used_web_fallback"] = True
    web_hits = web_fallback_search(state["rewritten_query"])
    combined = state["candidates"] + web_hits
    state["candidates"] = combined
    return state


def generate_node(state: RagState) -> RagState:
    answer = generate_answer(state["question"], state["reranked"], state["history"])
    state["answer"] = answer
    return state


def verify_citations_node(state: RagState) -> RagState:
    verification = verify_citations(state["answer"], state["reranked"])
    state["citations"] = verification
    return state


def groundedness_node(state: RagState) -> RagState:
    score, _reasoning = check_groundedness(state["answer"], state["reranked"])
    state["groundedness_score"] = score
    return state


def hallucination_node(state: RagState) -> RagState:
    result = detect_hallucination(state["answer"], state["reranked"])
    state["hallucination"] = result
    return state


def route_after_quality_checks(state: RagState) -> str:
    passed = (
        state["groundedness_score"] >= settings.groundedness_threshold
        and not state["hallucination"].get("hallucination_detected", False)
    )
    if passed or state.get("regenerated"):
        return "finalize"
    return "regenerate"


def regenerate_node(state: RagState) -> RagState:
    state["regenerated"] = True
    stricter_history = state["history"] + "\n(system: previous answer failed grounding check — be more conservative and only state what the context directly supports)"
    answer = generate_answer(state["question"], state["reranked"], stricter_history)
    state["answer"] = answer
    return state


def finalize(state: RagState) -> RagState:
    return state


def build_graph():
    graph = StateGraph(RagState)

    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank_candidates)
    graph.add_node("evaluate_context", evaluate_context)
    graph.add_node("web_fallback", web_fallback)
    graph.add_node("generate", generate_node)
    graph.add_node("verify_citations", verify_citations_node)
    graph.add_node("groundedness", groundedness_node)
    graph.add_node("hallucination", hallucination_node)
    graph.add_node("regenerate", regenerate_node)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("rewrite_query")
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "evaluate_context")

    graph.add_conditional_edges(
        "evaluate_context",
        route_after_context,
        {"web_fallback": "web_fallback", "generate": "generate"},
    )
    graph.add_edge("web_fallback", "rerank")

    graph.add_edge("generate", "verify_citations")
    graph.add_edge("verify_citations", "groundedness")
    graph.add_edge("groundedness", "hallucination")

    graph.add_conditional_edges(
        "hallucination",
        route_after_quality_checks,
        {"regenerate": "regenerate", "finalize": "finalize"},
    )
    graph.add_edge("regenerate", "verify_citations")
    graph.add_edge("finalize", END)

    return graph.compile()


rag_graph = build_graph()


def run_rag_pipeline(question: str, history: str) -> RagState:
    initial_state: RagState = {
        "question": question,
        "history": history,
        "retries": 0,
        "used_web_fallback": False,
        "regenerated": False,
    }
    final_state = rag_graph.invoke(initial_state)
    return final_state
