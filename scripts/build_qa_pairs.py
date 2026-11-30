"""Generate Q&A training pairs from indexed chunks (excludes private student data)."""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    from rag.vector_db import ChromaStore
    from config import settings, paths
    import ollama
    p, env = paths()
    cfg = settings()
    model = os.environ.get("COLLEGE_LLM_MODEL", cfg["llm"]["model"])
    client = ollama.Client(host=p["ollama_host"])

    store = ChromaStore()
    # Only non-private collections
    collections = ["academics", "notices", "exams", "external_wikipedia"]
    all_chunks = []
    for col in collections:
        c = store.collection(col)
        try:
            data = c.get(include=["documents", "metadatas"])
        except Exception:
            continue
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        for d, m in zip(docs, metas):
            all_chunks.append((col, d, m))

    print("Total chunks:", len(all_chunks))

    out_path = os.path.join(ROOT, "data", "training", "qa_pairs", "qa_pairs.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    seen_q = set()
    pairs = []
    # Load existing
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                try:
                    q = json.loads(line)["question"]
                    seen_q.add(q.lower().strip())
                except Exception:
                    pass

    for i, (col, chunk, meta) in enumerate(all_chunks):
        if not chunk or len(chunk) < 60:
            continue
        src = meta.get("source_path") or meta.get("url") or col
        prompt = (
            "Given the following text, generate 2 question-answer pairs that a college student might ask. "
            "Return ONLY a JSON array like: [{\"question\": \"...\", \"answer\": \"...\"}]. "
            "Answers must be based only on the text.\n\nText:\n" + chunk[:1200]
        )
        try:
            resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                               options={"temperature": 0.3}, think=False)
            content = (resp["message"]["content"] or "").strip()
        except Exception as e:
            print("LLM err", e)
            continue
        # parse JSON
        try:
            # find JSON array
            start = content.find("[")
            end = content.rfind("]")
            arr = json.loads(content[start:end+1])
        except Exception:
            continue
        for item in arr:
            q = (item.get("question") or "").strip()
            a = (item.get("answer") or "").strip()
            if not q or not a:
                continue
            if q.lower() in seen_q:
                continue
            seen_q.add(q.lower())
            pairs.append({"question": q, "answer": a, "source": src, "collection": col})
        time.sleep(0.5)
        if (i+1) % 5 == 0:
            print(f"Processed {i+1}/{len(all_chunks)}, pairs so far: {len(pairs)}")

    # Append new pairs
    with open(out_path, "a", encoding="utf-8") as f:
        for pr in pairs:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    print("New pairs added:", len(pairs))
    # total
    total = sum(1 for _ in open(out_path, encoding="utf-8"))
    print("Total pairs:", total)

if __name__ == "__main__":
    main()