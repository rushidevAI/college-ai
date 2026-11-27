"""PPTX text extractor."""
from .base import ExtractedDoc


class PptxExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        from pptx import Presentation
        prs = Presentation(path)
        slides_text = []
        for i, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    texts.append(shape.text)
            slides_text.append(f"[Slide {i}]\n" + "\n".join(texts))
        text = "\n\n".join(slides_text)
        return ExtractedDoc(text=text, source_path=path, file_type="pptx",
                            metadata={"slides": len(prs.slides)})