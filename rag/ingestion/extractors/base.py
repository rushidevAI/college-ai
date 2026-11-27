"""Base extractor interface."""
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class ExtractedDoc:
    text: str
    pages: List[str] = field(default_factory=list)   # per-page text
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_path: str = ""
    file_type: str = ""


class BaseExtractor:
    def extract(self, path: str) -> ExtractedDoc:
        raise NotImplementedError