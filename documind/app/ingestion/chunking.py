"""Text cleaning + chunking — the data engineering step before embedding.

Strategy: clean noisy whitespace, then split on paragraph boundaries,
packing paragraphs into chunks of ~chunk_size characters with overlap
so context isn't lost at boundaries.
"""
import re
from dataclasses import dataclass


@dataclass
class TextChunk:
    index: int
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)              # collapse spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)           # collapse blank lines
    text = re.sub(r"[ ]*\n[ ]*", "\n", text)         # trim around newlines
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[TextChunk]:
    text = clean_text(text)
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # paragraph alone exceeds chunk size -> hard split by sentences
        if len(para) > chunk_size:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sentence in sentences:
                if len(current) + len(sentence) + 1 > chunk_size and current:
                    chunks.append(current.strip())
                    current = current[-overlap:] if overlap else ""
                current = f"{current} {sentence}".strip()
        else:
            if len(current) + len(para) + 2 > chunk_size and current:
                chunks.append(current.strip())
                current = current[-overlap:] if overlap else ""
            current = f"{current}\n\n{para}".strip() if current else para

    if current.strip():
        chunks.append(current.strip())

    return [TextChunk(index=i, text=chunk) for i, chunk in enumerate(chunks)]
