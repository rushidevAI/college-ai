import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.retrieval.retriever import build_where
import pprint
w = build_where("public", None, None)
pprint.pprint(w)