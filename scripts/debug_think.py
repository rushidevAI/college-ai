import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import settings, paths
import ollama
p, env = paths()
cfg = settings()
client = ollama.Client(host=p["ollama_host"])
prompt = "Context: Minimum 75% attendance required. Medical leave needs certificate within 3 days.\nQuestion: Medical leave certificate deadline?\nAnswer:"
for think in [False, True]:
    try:
        resp = client.chat(model=cfg["llm"]["model"], messages=[{"role":"user","content":prompt}], options={"temperature":0.2}, think=think)
        print("think=", think, "content=", repr(resp["message"].get("content")), "thinking_len=", len(resp["message"].get("thinking") or ""))
    except Exception as e:
        print("think=", think, "ERR", e)