"""Generator agent: produce an answer grounded strictly in the given documents."""

from __future__ import annotations

from ..llm.client import ChatClient
from ..models import RetrievedChunk
from ._prompting import UNTRUSTED_NOTICE, documents_block, tagged, without_copies

_SYSTEM = f"""You answer questions from the numbered documents you are given, and only from them.

- After each statement, put the number of the document that supports it in brackets: [1], \
or [1][3] for two documents.
- If the documents answer only part of the question, answer that part and say what they do \
not cover.
- If they answer none of it, say in one sentence that the documents do not answer the \
question. Never guess, and never use outside knowledge.
- Write in the language of the question. Start with the answer itself, without an \
introduction or remarks about these rules.

{UNTRUSTED_NOTICE}"""

MAX_FEEDBACK_CHARS = 1000


class GeneratorAgent:
    def __init__(
        self,
        client: ChatClient,
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        previous_answer: str | None = None,
        feedback: str | None = None,
    ) -> str:
        """Generate an answer; on retries, revise ``previous_answer`` using ``feedback``.

        ``feedback`` is the evaluator's account of what was wrong with the previous
        answer. Without it the model would be asked to "improve" an answer with no idea
        what to change.
        """
        user = f"{documents_block(rc.chunk for rc in chunks)}\n\n{tagged('question', query)}"
        if previous_answer:
            critique = (feedback or "").strip()[:MAX_FEEDBACK_CHARS]
            user += f"\n\nYour previous answer:\n{tagged('answer', previous_answer)}\n\n"
            if critique:
                user += f"What a reviewer found when checking it:\n{tagged('review', critique)}\n\n"
            user += (
                "Write the answer again. Keep what is right. Remove each statement that the "
                "documents do not support, or correct it, and add what was missing if the "
                "documents hold it. Do not mention the review."
            )
        reply = self.client.complete(
            model=self.model,
            system=_SYSTEM,
            user=user,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return without_copies(reply)
