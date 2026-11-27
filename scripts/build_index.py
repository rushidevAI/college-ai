"""Build a Chroma vector index from documents in data/."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings, paths

def main():
    cfg = settings()
    p, env = paths()
    data_dir = p["data_dir"]
    persist = os.path.join(p["project_root"], cfg["vector_db"]["persist_dir"])
    print("data_dir:", data_dir)
    print("persist:", persist)
    # Placeholder: implement chunking + embedding in Phase 2
    print("Index build not yet implemented (Phase 2).")

if __name__ == "__main__":
    main()