from app.generators.llm_client import generate
from app.prompts.templates import ANSWER_GENERATION_PROMPT


def build_context_block(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        source = c["metadata"].get("source", "unknown")
        page = c["metadata"].get("page")
        page_str = f", page {page}" if page else ""
        parts.append(f"[{c['id']}] (source: {source}{page_str})\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, chunks: list[dict], history: str) -> str:
    context = build_context_block(chunks)
    prompt = ANSWER_GENERATION_PROMPT.format(context=context, history=history, question=question)
    return generate(prompt, temperature=0.2)
