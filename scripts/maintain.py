"""Incremental index maintenance: new/changed/deleted files."""
import os, sys, json, hashlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def file_id(path):
    return hashlib.md5(path.encode()).hexdigest()

def main():
    from rag.ingestion.pipeline.ingest import ingest_file, infer_metadata
    from rag.vector_db import ChromaStore
    from rag.embeddings import Embedder
    store = ChromaStore()
    embedder = Embedder()
    manifest_path = os.path.join(ROOT, "data", "index_manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path))

    data_root = os.path.join(ROOT, "data", "college")
    current_files = {}
    for dirpath, _, files in os.walk(data_root):
        for fn in files:
            path = os.path.join(dirpath, fn)
            ext = os.path.splitext(fn)[1].lower()
            if ext in (".pdf", ".docx", ".pptx", ".txt", ".md", ".png", ".jpg", ".jpeg"):
                current_files[path] = os.path.getmtime(path)

    # deleted
    for path in list(manifest.keys()):
        if path not in current_files:
            fid = manifest[path]["file_id"]
            for col in ["academics", "notices", "exams", "admin", "external_wikipedia"]:
                try:
                    store.collection(col).delete(where={"file_id": fid})
                except Exception:
                    pass
            del manifest[path]
            print("Deleted chunks for", path)

    # new or changed
    for path, mtime in current_files.items():
        fid = file_id(path)
        if path in manifest and manifest[path].get("mtime") == mtime:
            continue
        # remove old chunks if changed
        if path in manifest:
            old_fid = manifest[path]["file_id"]
            for col in ["academics", "notices", "exams", "admin", "external_wikipedia"]:
                try:
                    store.collection(col).delete(where={"file_id": old_fid})
                except Exception:
                    pass
        try:
            n = ingest_file(path, store, embedder, data_root)
            print(f"Ingested {path}: {n} chunks")
        except Exception as e:
            print(f"ERROR {path}: {e}")
            continue
        manifest[path] = {"file_id": fid, "mtime": mtime}

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Manifest updated. Files tracked:", len(manifest))

if __name__ == "__main__":
    main()