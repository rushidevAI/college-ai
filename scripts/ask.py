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

if __name__ == "__main__":
    main()