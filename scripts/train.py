"""Training entrypoint (run on Colab T4)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings, paths

def main():
    p, env = paths()
    print("env:", env)
    print("checkpoints:", p.get("drive_checkpoints"))
    print("Training not yet implemented (Phase 3+).")

if __name__ == "__main__":
    main()