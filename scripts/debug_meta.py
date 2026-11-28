import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.vector_db import ChromaStore
s = ChromaStore()
r = s.query("external_wikipedia", "x", n_results=2)
print("meta access_role:", repr(r[0]["metadata"].get("access_role")))
r2 = s.query("external_wikipedia", "x", n_results=5, where={"access_role": {"$in": ["public"]}})
print("filtered count:", len(r2))
r3 = s.query("external_wikipedia", "x", n_results=5, where={"access_role": "public"})
print("eq count:", len(r3))