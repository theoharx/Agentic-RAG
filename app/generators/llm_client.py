"""
Thin wrapper around Ollama chat so the rest of the app doesn't care
which local model is running (llama3.1, qwen3, mistral, deepseek...).
"""
import json
import re

import ollama

from app.config.settings import settings

_client = ollama.Client(host=settings.ollama_base_url)


def generate(prompt: str, temperature: float = 0.2) -> str:
    response = _client.chat(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature},
    )
    return response["message"]["content"].strip()


def generate_json(prompt: str, temperature: float = 0.0) -> dict:
    """Generate and parse a JSON object, tolerating markdown code fences."""
    raw = generate(prompt, temperature=temperature)
    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {}
