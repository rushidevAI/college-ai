import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.vector_db import ChromaStore
from rag.retrieval import search
s = ChromaStore()
hits = search(s, "What is a data structure?", user_role="public", user_id="")
print("total", len(hits))
from collections import Counter
print(Counter(h["collection"] for h in hits))