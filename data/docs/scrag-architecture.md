# SCRAG architecture

SCRAG, short for Self-Correcting Retrieval-Augmented Generation, is an open
source Python service that answers questions over a document collection and
checks its own answers. It exposes the same core through a FastAPI REST API
and a Typer command-line interface.

A query passes through four stages. The retriever embeds the question and
fetches the most relevant chunks using dense, keyword or hybrid search. The
guardrail agent scores each chunk's relevance with a language model, drops
chunks below a threshold of 0.3, and says whether the kept chunks are enough to
answer the question. The generator agent writes an answer using only the kept
chunks and cites them by number. The evaluator agent lists the claims of the
answer and, for each one, the chunks that support it; the score is the share of
supported claims.

SCRAG corrects itself in two ways. If the guardrail finds the chunks
insufficient, or the evaluator finds that the answer lacks something, the
pipeline searches once more with other words and adds what it finds. If a claim
is not supported, the pipeline sends the previous answer and the evaluator's
explanation back to the generator and asks for an improved answer. The loop runs
at most two attempts by default and always returns the highest-scoring attempt,
so self-correction can never make the final answer worse. An answer passes only
if all of its claims are supported, which is a score of 1.0, the default pass
threshold.

If no chunk is relevant even after the second search, SCRAG answers that the
documents do not cover the question, and the evaluation status is abstained. If
the evaluator itself fails, the loop stops and the answer is reported with an
evaluation status of unavailable.

Components are wired together in a single composition root, so the embedding
model, vector store and language model provider can be swapped through
configuration. The default language model is qwen/qwen3.8-27b served by Groq,
with openai/gpt-oss-120b as the evaluator, so that no model grades its own
answers. Any OpenAI-compatible endpoint can be used instead.
