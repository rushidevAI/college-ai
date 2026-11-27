"""Audio/video transcription via faster-whisper."""
from .base import ExtractedDoc


class AudioExtractor:
    def __init__(self, model_size="base", device="cuda"):
        self.model_size = model_size
        self.device = device

    def extract(self, path: str) -> ExtractedDoc:
        from faster_whisper import WhisperModel
        model = WhisperModel(self.model_size, device=self.device, compute_type="float16" if self.device == "cuda" else "int8")
        segments, info = model.transcribe(path)
        lines = []
        for seg in segments:
            lines.append(f"[{seg.start:.1f}-{seg.end:.1f}] {seg.text}")
        text = "\n".join(lines)
        return ExtractedDoc(text=text, source_path=path, file_type="audio",
                            metadata={"language": getattr(info, "language", None)})