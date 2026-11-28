import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import settings, paths
import ollama
p, env = paths()
cfg = settings()
client = ollama.Client(host=p["ollama_host"])
prompt = "Context: Minimum 75% attendance required. Medical leave needs certificate within 3 days.\nQuestion: Medical leave certificate deadline?\nAnswer:"
resp = client.chat(model=cfg["llm"]["model"], messages=[{"role":"user","content":prompt}], options={"temperature":0.2})
print("FULL RESP:", repr(resp))
print("CONTENT:", repr(resp["message"].get("content")))
print("THINKING:", repr(resp["message"].get("thinking")))