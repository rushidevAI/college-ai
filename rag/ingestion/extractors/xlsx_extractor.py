"""Excel text extractor."""
from .base import ExtractedDoc


class XlsxExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        parts = []
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            parts.append(f"[Sheet: {sheet}]")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in cells):
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)
        return ExtractedDoc(text=text, source_path=path, file_type="xlsx",
                            metadata={"sheets": len(wb.sheetnames)})