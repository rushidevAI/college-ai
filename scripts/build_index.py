"""Build/rebuild the vector index from data/college and DB."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    from rag.ingestion import ingest_folder
    from rag.vector_db import ChromaStore
    from database import init_db
    init_db()
    store = ChromaStore()
    # reset collections
    import chromadb
    p, env = __import__("config").paths()
    # ingest files
    data_root = os.path.join(p["data_dir"], "college") if "college" not in p["data_dir"] else p["data_dir"]
    if not os.path.exists(data_root):
        data_root = os.path.join(ROOT, "data", "college")
    print("Ingesting from:", data_root)
    n = ingest_folder(data_root, store=store, root=data_root)
    print("Total file chunks ingested:", n)
    # Sync student DB -> student_records collection
    from database import get_conn, rows_to_sentences
    conn = get_conn()
    sids = [r[0] for r in conn.execute("SELECT student_id FROM students").fetchall()]
    conn.close()
    if sids:
        from rag.embeddings import Embedder
        emb = Embedder()
        col = store.collection("student_records")
        total_db = 0
        for sid in sids:
            conn = get_conn()
            sents = rows_to_sentences(conn, sid)
            conn.close()
            if not sents:
                continue
            vecs = emb.embed(sents)
            metas = [{"type": "student_record", "access_role": "student", "student_id": sid,
                      "source_path": f"db:{sid}", "course": "", "semester": "", "subject": "",
                      "year": "", "file_id": f"db_{sid}", "last_modified": ""} for _ in sents]
            ids = [f"db_{sid}_{i}" for i in range(len(sents))]
            col.add(documents=sents, embeddings=vecs, metadatas=metas, ids=ids)
            total_db += len(sents)
        print("DB sentences ingested:", total_db)
    for c in ["academics","notices","exams","student_records","admin"]:
        print(c, store.count(c))

if __name__ == "__main__":
    main()