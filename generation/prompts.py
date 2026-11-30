"""
Prompt templates for answer generation.

Both RAG and OKF systems use the IDENTICAL prompt template so that
any difference in answer quality is attributable to retrieval, not prompting.

The model is instructed to:
  1. Answer using only the provided evidence.
  2. Give a concise answer (consistent with HotpotQA's short expected answers).
  3. Say "I cannot determine the answer from the given evidence" if insufficient.
"""

ANSWER_PROMPT_TEMPLATE = """\
You are a question-answering assistant. Answer the question using ONLY the provided evidence passages. Be concise. If the answer is a person, place, or thing, give just the name. If yes/no, answer yes or no. If you cannot determine the answer from the evidence, say exactly: "I cannot determine the answer from the given evidence."

Evidence:
{evidence}

Question: {question}

Answer:"""


def build_answer_prompt(question: str, evidence: str) -> str:
    """Format the answer prompt with question and retrieved evidence."""
    return ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        evidence=evidence if evidence.strip() else "[No evidence retrieved]",
    )
