"""Text cleaning utilities."""
import re


def clean_text(text: str) -> str:
    if not text:
        return ""
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove common page number lines
    text = re.sub(r"(?m)^\s*Page\s+\d+\s*(of\s*\d+)?\s*$", "", text, flags=re.I)
    text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def strip_headers(text: str, headers=None) -> str:
    if not headers:
        return text
    for h in headers:
        text = text.replace(h, "")
    return text