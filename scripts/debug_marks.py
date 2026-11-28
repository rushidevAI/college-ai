import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.vector_db import ChromaStore
from rag.retrieval import search
from rag.generation import generate

store = ChromaStore()
q = "Rahul's marks in Data Structures?"
hits = search(store, q, user_role="student", user_id="S001")
print("num hits", len(hits))
for h in hits[:5]:
    print("-", repr(h["text"][:90]), "|", h["metadata"].get("student_id"))
r = generate(q, hits, role="student")
print("ANSWER:", repr(r["answer"]))