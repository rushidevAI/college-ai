"""Training loop: Wikipedia topic-by-topic -> Q&A data -> train -> evaluate."""
import os, sys, json, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def fetch_wikipedia(topic):
    """Fetch a Wikipedia article as clean text."""
    import requests, urllib.parse
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "prop": "extracts", "explaintext": "1",
              "titles": topic, "format": "json"}
    headers = {"User-Agent": "CollegeAgentBot/1.0 (educational)"}
    r = requests.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()
    pages = data["query"]["pages"]
    page = list(pages.values())[0]
    if "missing" in page:
        return None, "page missing"
    return page.get("extract", ""), page.get("title", topic)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", nargs="+", default=None, help="Wikipedia topics to process")
    ap.add_argument("--max-topics", type=int, default=5, help="Max topics to process")
    ap.add_argument("--skip-train", action="store_true", help="Only generate data, don't train")
    ap.add_argument("--smoke", action="store_true", help="Smoke test (small)")
    args = ap.parse_args()

    from rag.ingestion.cleaners import clean_text
    from rag.ingestion.chunkers import chunk_text
    from rag.vector_db import ChromaStore
    from config import settings, paths
    import ollama

    p, env = paths()
    cfg = settings()
    model = cfg["llm"]["model"]
    client = ollama.Client(host=p["ollama_host"])

    # Default topics if none provided
    if args.topics is None:
        args.topics = [
            "Data structure", "Hash table", "Binary search tree",
            "Graph (abstract data type)", "Sorting algorithm",
            "Recursion (computer science)", "Object-oriented programming",
            "Database", "Operating system", "Machine learning",
        ]
    args.topics = args.topics[:args.max_topics]

    store = ChromaStore()
    out_path = os.path.join(ROOT, "data", "training", "qa_pairs", "qa_pairs.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    seen_q = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                try:
                    seen_q.add(json.loads(line)["question"].lower().strip())
                except Exception:
                    pass

    total_new = 0
    for ti, topic in enumerate(args.topics, 1):
        print(f"\n{'='*50}")
        print(f"[{ti}/{len(args.topics)}] Topic: {topic}")
        print(f"{'='*50}")

        # 1. Fetch Wikipedia
        text, title = fetch_wikipedia(topic)
        if text is None:
            print(f"  Skipping: {title}")
            continue
        text = clean_text(text)
        print(f"  Fetched {len(text)} chars")

        # 2. Chunk
        chunks = chunk_text(text)
        print(f"  Chunks: {len(chunks)}")

        # 3. Generate Q&A pairs per chunk
        pairs_this_topic = 0
        for ci, chunk in enumerate(chunks):
            if len(chunk) < 60:
                continue
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            prompt = (
                "Given the following text about " + topic + ", generate 2 question-answer pairs "
                "that a student might ask. Return ONLY a JSON array: "
                '[{"question": "...", "answer": "..."}]. Answers must be based only on the text.\n\n'
                "Text:\n" + chunk[:1200]
            )
            try:
                resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                                   options={"temperature": 0.3}, think=False)
                content = (resp["message"]["content"] or "").strip()
            except Exception as e:
                print(f"  LLM err: {e}")
                continue
            try:
                start = content.find("[")
                end = content.rfind("]")
                arr = json.loads(content[start:end+1])
            except Exception:
                continue
            for item in arr:
                q = (item.get("question") or "").strip()
                a = (item.get("answer") or "").strip()
                if not q or not a or q.lower() in seen_q:
                    continue
                seen_q.add(q.lower())
                pair = {"question": q, "answer": a, "source": url,
                        "collection": "external_wikipedia", "topic": topic}
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                pairs_this_topic += 1
                total_new += 1
            time.sleep(0.3)
        print(f"  Generated {pairs_this_topic} Q&A pairs")

        # 4. Embed chunks into vector DB
        try:
            from rag.embeddings import Embedder
            emb = Embedder()
            vecs = emb.embed(chunks)
            col = store.collection("external_wikipedia")
            metas = [{"type": "web", "source": "wikipedia", "topic": topic,
                      "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                      "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "licence": "CC BY-SA 4.0", "access_role": "public",
                      "course": "", "semester": "", "subject": "", "year": "",
                      "source_path": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                      "file_id": f"wiki_{topic}", "last_modified": time.strftime("%Y-%m-%dT%H:%M:%S")}
                     for _ in chunks]
            import json as _j
            clean_meta = []
            for m in metas:
                cm = {}
                for k, v in m.items():
                    if v is None: cm[k] = ""
                    elif isinstance(v, (list, dict)): cm[k] = _j.dumps(v)
                    else: cm[k] = v
                clean_meta.append(cm)
            ids = [f"wiki_{topic}_{i}" for i in range(len(chunks))]
            col.add(documents=chunks, embeddings=vecs, metadatas=clean_meta, ids=ids)
            print(f"  Indexed {len(chunks)} chunks")
        except Exception as e:
            print(f"  Index error: {e}")

    print(f"\n{'='*50}")
    print(f"Total new Q&A pairs: {total_new}")
    total = sum(1 for _ in open(out_path, encoding="utf-8"))
    print(f"Total pairs in file: {total}")
    print(f"{'='*50}")

    if args.skip_train:
        print("Skipping training (--skip-train)")
        return

    # 5. Split data
    print("\nSplitting data...")
    os.system(f'"{sys.executable}" scripts/split_data.py')

    # 6. Train mini model
    print("\nTraining mini model...")
    smoke_flag = "--smoke" if args.smoke else ""
    steps = "50" if args.smoke else "500"
    os.system(f'"{sys.executable}" scripts/train.py {smoke_flag} --max-steps {steps}')

    # 7. Evaluate
    print("\nEvaluating...")
    os.system(f'"{sys.executable}" scripts/evaluate.py --version topic_loop')

    print("\nDone! Check evaluation/results/ for scores.")

if __name__ == "__main__":
    main()