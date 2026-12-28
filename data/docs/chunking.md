# Chunking documents for retrieval

Retrieval systems rarely index whole documents. Long documents are split into
smaller passages called chunks, and each chunk is embedded and searched
separately. Chunking matters because an embedding of a very long text averages
many topics together, which makes it hard to match a specific question, and
because the language model's context window can only hold a limited amount of
retrieved text.

By default, a SCRAG chunk has at most 1000 characters and repeats up to 150
characters of the chunk before it, which is called the overlap. A chunk ends
after a complete sentence where possible. A sentence that is too long for one
chunk is divided between lines, then between words, and the chunker only falls
back to hard character cuts when such a sentence has no line break or space to
cut at. A heading stays with the text that follows it.

There is a second limit, because the embedding model reads 256 tokens and
ignores the rest without a warning. English text stays below that at 1000
characters, but German, Urdu and tables need more tokens for the same length.
SCRAG counts the tokens and makes those chunks shorter, so that no part of a
document is left out of the vector search.

Chunk size is a trade-off. Small chunks give precise matches but may lose the
surrounding context needed to answer a question. Large chunks keep context but
dilute the embedding and consume more of the prompt budget. Semantic chunking
is an alternative that groups sentences by topic similarity instead of by a
fixed length.

Every SCRAG chunk records its source file, its position within that file, and
a hash of the source document's content, which is used to detect when a
document has changed and needs to be re-indexed.
