"""Text cleaning and chunking for retrieval."""

from __future__ import annotations

import re
from typing import Any


Chunk = dict[str, Any]


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common extraction noise."""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def chunk_papers(
    papers: list[dict[str, Any]],
    chunk_size: int = 900,
    overlap: int = 150,
    min_chars: int = 120,
) -> list[Chunk]:
    """Convert normalized papers into metadata-rich retrieval chunks."""
    chunks: list[Chunk] = []
    for paper in papers:
        chunk_number = 0
        for section in paper.get("sections", []):
            section_title = section.get("section_title") or "Unknown"
            text = clean_text(section.get("text", ""))
            for piece in split_text(text, chunk_size=chunk_size, overlap=overlap):
                if len(piece) < min_chars:
                    continue
                chunk_id = f"{paper['paper_id']}::{chunk_number:04d}"
                chunks.append(
                    {
                        "paper_id": paper["paper_id"],
                        "paper_title": paper["paper_title"],
                        "source_file": paper["source_file"],
                        "section_title": section_title,
                        "chunk_id": chunk_id,
                        "text": piece,
                    }
                )
                chunk_number += 1
    return chunks


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into mostly paragraph-aware character chunks."""
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_sliding_windows(paragraph, chunk_size, overlap))
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            current = paragraph

    if current:
        chunks.append(current.strip())

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: list[str] = []
    previous_tail = ""
    for chunk in chunks:
        combined = f"{previous_tail}\n\n{chunk}".strip() if previous_tail else chunk
        overlapped.append(combined[-chunk_size:])
        previous_tail = chunk[-overlap:]
    return overlapped


def _sliding_windows(text: str, chunk_size: int, overlap: int) -> list[str]:
    step = max(1, chunk_size - overlap)
    return [text[start : start + chunk_size].strip() for start in range(0, len(text), step)]
