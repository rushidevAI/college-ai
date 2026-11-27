"""Plain text / markdown extractor."""
from .base import ExtractedDoc


class TextExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return ExtractedDoc(text=text, source_path=path, file_type="text")