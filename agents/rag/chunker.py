"""Text chunker for the RAG knowledge base.

Splits textbook entries into fixed-size chunks using LangChain's
RecursiveCharacterTextSplitter with the spec-mandated parameters:
  - chunk_size:    500 characters
  - chunk_overlap: 50 characters

Why RecursiveCharacterTextSplitter over a simple character split?
It tries to split on natural separators first (paragraphs → sentences →
words → characters), falling back to raw character boundaries only when
needed. This keeps chunks semantically coherent where possible.

Why overlap at all?
A concept that spans a chunk boundary would be invisible to both chunks
without it. 50-char overlap ensures the boundary region is present in
two adjacent chunks, so a query can retrieve the right context even if
the key phrase sits near a cut point.

Input:  list[dict] from loaders/textbook_loader.py
Output: list[KnowledgeChunk] with placeholder zero embeddings.
        Real embeddings are added by agents/rag/indexer.py (T2.3).
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import KnowledgeChunk

CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

_PLACEHOLDER_EMBEDDING: list[float] = [0.0] * 384

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)


def chunk_entries(entries: list[dict]) -> list[KnowledgeChunk]:
    """Split textbook entries into KnowledgeChunk instances.

    Each entry's text is split independently. The chunk_index is global
    across all entries (not reset per entry) so it serves as a unique ID
    for FAISS indexing.

    Entries with empty text are silently skipped.

    Args:
        entries: List of dicts with keys: text, topic, field, subfield.
                 Produced by loaders/textbook_loader.py.

    Returns:
        List of KnowledgeChunk instances with placeholder zero embeddings.
    """
    chunks: list[KnowledgeChunk] = []
    for entry in entries:
        text = entry.get("text", "")
        if not text:
            continue
        texts = _splitter.split_text(text)
        for fragment in texts:
            chunks.append(
                KnowledgeChunk(
                    content=fragment,
                    source_topic=entry.get("topic", ""),
                    source_field=entry.get("field", ""),
                    chunk_index=len(chunks),
                    embedding=_PLACEHOLDER_EMBEDDING,
                )
            )
    return chunks
