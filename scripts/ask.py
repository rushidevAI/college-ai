"""Ask the College Agent a question (RAG). Usage: python scripts/ask.py "question" [role=student] [user=S001]"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    question = " ".join(a for a in sys.argv[1:] if not a.startswith(("role=", "user="))) or "What can you help with?"
    role = os.environ.get("COLLEGE_ROLE", "student")
    user_id = os.environ.get("COLLEGE_USER", "")
    for a in sys.argv[1:]:
        if a.startswith("role="):
            role = a.split("=", 1)[1]
        elif a.startswith("user="):
            user_id = a.split("=", 1)[1]

    from rag.vector_db import ChromaStore
    from rag.retrieval import search
    from rag.generation import generate

    store = ChromaStore()
    hits = search(store, question, user_role=role, user_id=user_id)
    result = generate(question, hits, role=role)
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(" -", s)

    # Optional Q&A logging for training data
    if os.environ.get("COLLEGE_LOG_QA", "").lower() in ("1", "true", "yes"):
        try:
            import json, datetime
            log_dir = os.path.join(ROOT, "data", "training", "raw")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "qa_log.jsonl")
            entry = {
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
                "role": role,
                "timestamp": datetime.datetime.now().isoformat(),
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

if __name__ == "__main__":
    main()