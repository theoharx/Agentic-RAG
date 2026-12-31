QUERY_REWRITE_PROMPT = """You rewrite user questions into clear, standalone search queries.
Use the conversation history only to resolve pronouns/references.
Return ONLY the rewritten query, nothing else.

Conversation history:
{history}

User question: {question}

Rewritten query:"""


ANSWER_GENERATION_PROMPT = """You are a precise assistant that answers ONLY using the provided context.
Every factual claim must be traceable to a specific [chunk_id] in the context.
Cite chunk ids inline like [chunk_id] right after the claim they support.
If the context does not contain the answer, say so explicitly — do not guess.

Context:
{context}

Conversation history:
{history}

Question: {question}

Answer (with inline [chunk_id] citations):"""


CITATION_VERIFICATION_PROMPT = """For each sentence in the ANSWER below, determine if it is
directly supported by the CONTEXT. Respond in strict JSON as a list of objects:
[{{"sentence": "...", "supported": true/false, "chunk_id": "..."}}]

CONTEXT:
{context}

ANSWER:
{answer}

JSON:"""


GROUNDEDNESS_PROMPT = """Rate how well the ANSWER is grounded in the CONTEXT on a 0.0-1.0 scale.
1.0 = every claim is directly supported. 0.0 = answer is unrelated/fabricated.
Respond in strict JSON: {{"score": 0.0-1.0, "reasoning": "..."}}

CONTEXT:
{context}

ANSWER:
{answer}

JSON:"""


HALLUCINATION_CHECK_PROMPT = """Analyze the ANSWER for hallucinations against the CONTEXT.
Respond in strict JSON:
{{"hallucination_detected": true/false, "unsupported_claims": ["..."], "confidence": 0.0-1.0}}

CONTEXT:
{context}

ANSWER:
{answer}

JSON:"""


CONTEXT_SUFFICIENCY_PROMPT = """Given the QUESTION and the retrieved CONTEXT, rate from 0.0 to 1.0
how sufficient this context is to fully answer the question.
Respond in strict JSON: {{"score": 0.0-1.0, "missing_info": "..."}}

QUESTION: {question}

CONTEXT:
{context}

JSON:"""
