"""Extractor registry."""
import os

from .pdf_extractor import PdfExtractor
from .docx_extractor import DocxExtractor
from .pptx_extractor import PptxExtractor
from .text_extractor import TextExtractor
from .ocr_extractor import OcrExtractor
from .audio_extractor import AudioExtractor
from .xlsx_extractor import XlsxExtractor

_EXT_MAP = {
    ".pdf": PdfExtractor,
    ".docx": DocxExtractor,
    ".pptx": PptxExtractor,
    ".xlsx": XlsxExtractor,
    ".txt": TextExtractor,
    ".md": TextExtractor,
    ".png": OcrExtractor,
    ".jpg": OcrExtractor,
    ".jpeg": OcrExtractor,
    ".wav": AudioExtractor,
    ".mp3": AudioExtractor,
    ".mp4": AudioExtractor,
    ".m4a": AudioExtractor,
}


def get_extractor(path):
    ext = os.path.splitext(path)[1].lower()
    cls = _EXT_MAP.get(ext)
    if cls is None:
        return TextExtractor()
    if cls is AudioExtractor:
        return AudioExtractor()
    return cls()