"""Ask the College Agent a question using Ollama."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings, paths

def main():
    cfg = settings()
    p, env = paths()
    model = cfg["llm"]["model"]
    try:
        import ollama
        client = ollama.Client(host=p["ollama_host"])
        prompt = " ".join(sys.argv[1:]) or "Hello! Introduce yourself as the College Agent."
        resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}])
        print(resp["message"]["content"])
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    main()