"""Sentence-safe, table-safe chunker."""
import re

MAX_CHARS = 900
OVERLAP = 120


def _split_sentences(text: str):
    # Split on sentence boundaries but keep abbreviations reasonable
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP):
    """Return list of text chunks, never cutting a sentence or table row group."""
    chunks = []
    # Split into blocks separated by blank lines; keep table blocks intact
    blocks = re.split(r"\n\s*\n", text)
    current = ""
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        # If block is a table (contains |), treat as atomic if small enough
        is_table = "|" in block and block.count("\n") >= 1
        if is_table:
            if len(current) + len(block) + 2 > max_chars and current:
                chunks.append(current.strip())
                current = block
            else:
                current = (current + "\n\n" + block).strip() if current else block
            continue
        # Normal block: split into sentences
        for sent in _split_sentences(block):
            if len(current) + len(sent) + 1 > max_chars and current:
                chunks.append(current.strip())
                # overlap
                tail = current[-overlap:] if overlap and len(current) > overlap else ""
                current = (tail + " " + sent).strip() if tail else sent
            else:
                current = (current + " " + sent).strip() if current else sent
    if current.strip():
        chunks.append(current.strip())
    # Filter tiny chunks
    return [c for c in chunks if len(c) >= 30]