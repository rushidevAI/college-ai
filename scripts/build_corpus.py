"""Build a cleaned text corpus from indexed chunks for tokenizer training."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    from rag.vector_db import ChromaStore
    store = ChromaStore()
    collections = ["academics", "notices", "exams", "external_wikipedia"]
    lines = []
    for col in collections:
        try:
            data = store.collection(col).get(include=["documents"])
        except Exception:
            continue
        for d in data.get("documents", []):
            if d and d.strip():
                lines.append(d.strip())
    corpus_path = os.path.join(ROOT, "data", "training", "cleaned", "corpus.txt")
    os.makedirs(os.path.dirname(corpus_path), exist_ok=True)
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(lines))
    print("Wrote", len(lines), "chunks to", corpus_path)
    print("Size:", os.path.getsize(corpus_path), "bytes")

if __name__ == "__main__":
    main()