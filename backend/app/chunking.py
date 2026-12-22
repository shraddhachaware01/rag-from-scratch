"""Text chunking, written from scratch.

Splits a document into overlapping word windows so that ideas that cross a
chunk boundary still appear whole in at least one chunk.
"""
from dataclasses import dataclass


@dataclass
class Chunk:
    doc_id: str
    title: str
    index: int
    text: str


def chunk_text(doc_id: str, title: str, text: str, chunk_size: int = 180, overlap: int = 40) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks, start, i = [], 0, 0
    while start < len(words):
        piece = words[start:start + chunk_size]
        chunks.append(Chunk(doc_id=doc_id, title=title, index=i, text=" ".join(piece)))
        if start + chunk_size >= len(words):
            break
        start += chunk_size - overlap
        i += 1
    return chunks
