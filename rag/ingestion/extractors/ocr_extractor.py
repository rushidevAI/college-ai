"""OCR extractor for images."""
from .base import ExtractedDoc


class OcrExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        import pytesseract
        from PIL import Image
        img = Image.open(path)
        text = pytesseract.image_to_string(img)
        return ExtractedDoc(text=text, source_path=path, file_type="image")