"""Chroma vector store wrapper with multiple collections."""
import os
import uuid
from config import settings, paths

COLLECTIONS = ["academics", "notices", "exams", "student_records", "admin", "external_wikipedia"]

ROLE_HIERARCHY = {
    "public": ["public"],
    "student": ["public", "student"],
    "faculty": ["public", "student", "faculty"],
    "admin": ["public", "student", "faculty", "admin"],
}


def allowed_roles(role: str):
    return ROLE_HIERARCHY.get(role, ["public"])


class ChromaStore:
    def __init__(self, persist_dir=None):
        import chromadb
        p, env = paths()
        if persist_dir is None:
            persist_dir = os.path.join(p["project_root"], settings()["vector_db"]["persist_dir"])
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collections = {}
        for name in COLLECTIONS:
            self.collections[name] = self.client.get_or_create_collection(name=name)

    def collection(self, name):
        if name not in self.collections:
            self.collections[name] = self.client.get_or_create_collection(name=name)
        return self.collections[name]

    def add_chunks(self, collection, chunks, metadatas, ids=None):
        col = self.collection(collection)
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in chunks]
        # Chroma requires metadata values be str/int/float/bool
        clean_meta = []
        for m in metadatas:
            cm = {}
            for k, v in m.items():
                if v is None:
                    cm[k] = ""
                elif isinstance(v, (list, dict)):
                    cm[k] = str(v)
                else:
                    cm[k] = v
            clean_meta.append(cm)
        col.add(documents=chunks, metadatas=clean_meta, ids=ids)
        return ids

    def query(self, collection, query_text, n_results=5, where=None):
        col = self.collection(collection)
        kwargs = {"query_texts": [query_text], "n_results": n_results}
        if where:
            kwargs["where"] = where
        try:
            res = col.query(**kwargs)
        except Exception:
            # Do NOT retry without filter - that could leak data across roles.
            # Return empty results on error.
            res = {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        ids = res.get("ids", [[]])[0]
        out = []
        for i, d in enumerate(docs):
            out.append({"id": ids[i], "text": d, "metadata": metas[i], "distance": dists[i] if i < len(dists) else None})
        return out

    def count(self, collection):
        return self.collection(collection).count()