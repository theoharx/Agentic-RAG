from app.generators.llm_client import generate_json
from app.prompts.templates import HALLUCINATION_CHECK_PROMPT


def detect_hallucination(answer: str, chunks: list[dict]) -> dict:
    from app.generators.answer_generator import build_context_block

    context = build_context_block(chunks)
    prompt = HALLUCINATION_CHECK_PROMPT.format(context=context, answer=answer)
    result = generate_json(prompt)

    if not result:
        return {"hallucination_detected": True, "unsupported_claims": [], "confidence": 0.0}
    return result
