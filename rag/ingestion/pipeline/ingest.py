"""Ingestion pipeline: walk, extract, clean, chunk, embed, store."""
import os
import hashlib
import json
from datetime import datetime

from rag.ingestion.extractors import get_extractor
from rag.ingestion.cleaners import clean_text
from rag.ingestion.chunkers import chunk_text
from rag.embeddings import Embedder
from rag.vector_db import ChromaStore, COLLECTIONS


def infer_metadata(path, root):
    rel = os.path.relpath(path, root).replace("\\", "/")
    parts = rel.split("/")
    meta = {
        "type": "document",
        "course": "",
        "semester": "",
        "subject": "",
        "year": "",
        "source_path": path,
        "access_role": "student",
        "file_id": hashlib.md5(path.encode()).hexdigest(),
        "last_modified": datetime.fromtimestamp(os.path.getmtime(path)).isoformat(),
        "collection": "academics",
    }
    # data/college/...
    # find 'college' segment
    if "college" in parts:
        idx = parts.index("college")
        segs = parts[idx + 1:]
    else:
        segs = parts

    if not segs:
        return meta

    category = segs[0]
    if category == "academics":
        meta["collection"] = "academics"
        meta["access_role"] = "student"
        # academics/<course>/<semester>/<subject>/<type>/file
        if len(segs) > 1: meta["course"] = segs[1]
        if len(segs) > 2: meta["semester"] = segs[2]
        if len(segs) > 3: meta["subject"] = segs[3]
        if len(segs) > 4: meta["type"] = segs[4]
    elif category == "exams":
        meta["collection"] = "exams"
        meta["access_role"] = "student"
        if len(segs) > 1: meta["year"] = segs[1]
        if len(segs) > 2: meta["semester"] = segs[2]
        if len(segs) > 3: meta["type"] = segs[3]
    elif category == "notices":
        meta["collection"] = "notices"
        meta["access_role"] = "public"
        if len(segs) > 1: meta["year"] = segs[1]
        meta["type"] = "notice"
    elif category == "students":
        meta["collection"] = "student_records"
        meta["access_role"] = "student"
        if len(segs) > 1: meta["student_id"] = segs[1]
        meta["type"] = "student_record"
    elif category in ("finance",):
        meta["collection"] = "admin"
        meta["access_role"] = "admin"
        if len(segs) > 1: meta["year"] = segs[1]
        meta["type"] = "finance"
    elif category in ("faculty", "library", "events", "admin"):
        meta["collection"] = "admin"
        meta["access_role"] = "faculty"
        meta["type"] = category
    else:
        meta["collection"] = "academics"
    return meta


def ingest_file(path, store, embedder, root, overrides=None):
    meta = infer_metadata(path, root)
    if overrides:
        meta.update(overrides)
    collection = meta.pop("collection", "academics")
    if collection not in COLLECTIONS:
        collection = "academics"
    extractor = get_extractor(path)
    doc = extractor.extract(path)
    text = clean_text(doc.text)
    if not text.strip():
        return 0
    chunks = chunk_text(text)
    if not chunks:
        return 0
    # metadata per chunk
    metas = []
    for i, c in enumerate(chunks):
        m = dict(meta)
        m["chunk_index"] = i
        m["num_chunks"] = len(chunks)
        metas.append(m)
    vecs = embedder.embed(chunks)
    # store with documents; chroma embeds again? We pass documents; chroma will embed using default. 
    # To use our embeddings, use collection.add with embeddings.
    col = store.collection(collection)
    ids = [f"{meta['file_id']}_{i}" for i in range(len(chunks))]
    # clean metadata
    clean_meta = []
    for m in metas:
        cm = {}
        for k, v in m.items():
            if v is None:
                cm[k] = ""
            elif isinstance(v, (list, dict)):
                cm[k] = json.dumps(v)
            else:
                cm[k] = v
        clean_meta.append(cm)
    col.add(documents=chunks, embeddings=vecs, metadatas=clean_meta, ids=ids)
    return len(chunks)


def ingest_folder(folder, store=None, embedder=None, root=None):
    if store is None:
        store = ChromaStore()
    if embedder is None:
        embedder = Embedder()
    if root is None:
        root = folder
    total = 0
    for dirpath, _, files in os.walk(folder):
        for fn in files:
            path = os.path.join(dirpath, fn)
            ext = os.path.splitext(fn)[1].lower()
            if ext in (".pdf", ".docx", ".pptx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".wav", ".mp3", ".mp4", ".m4a"):
                try:
                    n = ingest_file(path, store, embedder, root)
                    total += n
                    print(f"ingested {path}: {n} chunks")
                except Exception as e:
                    print(f"ERROR {path}: {e}")
    return total