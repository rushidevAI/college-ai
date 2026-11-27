"""DOCX text extractor (paragraphs + tables)."""
from .base import ExtractedDoc


class DocxExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        from docx import Document
        doc = Document(path)
        parts = []
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text)
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                parts.append(" | ".join(cells))
        text = "\n".join(parts)
        return ExtractedDoc(text=text, source_path=path, file_type="docx",
                            metadata={"paragraphs": len(doc.paragraphs), "tables": len(doc.tables)})