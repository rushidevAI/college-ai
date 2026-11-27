"""Embedding wrapper around sentence-transformers."""
import os
from config import settings


class Embedder:
    def __init__(self, model_name=None, device=None):
        from sentence_transformers import SentenceTransformer
        cfg = settings()["embeddings"]
        self.model_name = model_name or cfg["model"]
        self.device = device or cfg.get("device", "cuda")
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
        except Exception:
            self.device = "cpu"
            self.model = SentenceTransformer(self.model_name, device="cpu")

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_one(self, text):
        return self.embed([text])[0]