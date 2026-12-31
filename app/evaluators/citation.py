import re

from app.generators.llm_client import generate_json
from app.prompts.templates import CITATION_VERIFICATION_PROMPT


def extract_cited_chunk_ids(answer: str) -> list[str]:
    return re.findall(r"\[([a-f0-9]{16})\]", answer)


def verify_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """
    Returns a list of {sentence, supported, chunk_id} — used to build
    the final Citation objects and to strip unsupported claims if needed.
    """
    from app.generators.answer_generator import build_context_block

    context = build_context_block(chunks)
    prompt = CITATION_VERIFICATION_PROMPT.format(context=context, answer=answer)
    result = generate_json(prompt)

    if isinstance(result, list):
        return result
    return []
