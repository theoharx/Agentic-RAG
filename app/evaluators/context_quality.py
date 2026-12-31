from app.generators.answer_generator import build_context_block
from app.generators.llm_client import generate_json
from app.prompts.templates import CONTEXT_SUFFICIENCY_PROMPT


def evaluate_context_sufficiency(question: str, chunks: list[dict]) -> tuple[float, str]:
    if not chunks:
        return 0.0, "no chunks retrieved"

    context = build_context_block(chunks)
    prompt = CONTEXT_SUFFICIENCY_PROMPT.format(question=question, context=context)
    result = generate_json(prompt)

    score = float(result.get("score", 0.0)) if result else 0.0
    missing = result.get("missing_info", "") if result else "evaluation failed"
    return score, missing
