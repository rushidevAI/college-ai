"""PDF text extractor with OCR fallback for scanned pages."""
import os
from .base import ExtractedDoc


class PdfExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        pages = []
        text_parts = []
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                for i, page in enumerate(pdf.pages):
                    t = page.extract_text() or ""
                    if len(t.strip()) < 40:
                        # OCR fallback
                        try:
                            img = page.to_image(resolution=200).original
                            import pytesseract
                            t = pytesseract.image_to_string(img)
                        except Exception:
                            pass
                    pages.append(t)
                    text_parts.append(t)
        except Exception as e:
            # Fallback to pypdf
            try:
                from pypdf import PdfReader
                reader = PdfReader(path)
                for page in reader.pages:
                    t = page.extract_text() or ""
                    pages.append(t)
                    text_parts.append(t)
            except Exception as e2:
                raise RuntimeError(f"PDF extract failed: {e}; {e2}")
        text = "\n\n".join(text_parts)
        return ExtractedDoc(
            text=text, pages=pages, source_path=path, file_type="pdf",
            metadata={"num_pages": len(pages)},
        )