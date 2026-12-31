from app.generators.llm_client import generate_json
from app.prompts.templates import GROUNDEDNESS_PROMPT


def check_groundedness(answer: str, chunks: list[dict]) -> tuple[float, str]:
    from app.generators.answer_generator import build_context_block

    context = build_context_block(chunks)
    prompt = GROUNDEDNESS_PROMPT.format(context=context, answer=answer)
    result = generate_json(prompt)

    score = float(result.get("score", 0.0)) if result else 0.0
    reasoning = result.get("reasoning", "") if result else "evaluation failed"
    return score, reasoning
