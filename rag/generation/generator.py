"""Answer generation with sources via Ollama."""
import os
from config import settings, paths


def load_prompt():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "qa.txt")
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def format_context(hits):
    lines = []
    for i, h in enumerate(hits, 1):
        src = h.get("metadata", {}).get("source_path", "unknown")
        lines.append(f"[{i}] ({src})\n{h['text']}")
    return "\n\n".join(lines)


def generate(question, hits, role="student", model=None):
    cfg = settings()
    p, env = paths()
    model = model or os.environ.get("COLLEGE_LLM_MODEL", cfg["llm"]["model"])
    prompt_tmpl = load_prompt()
    context = format_context(hits) if hits else "No relevant context found."
    prompt = prompt_tmpl.format(role=role, context=context, question=question)
    import ollama
    client = ollama.Client(host=p["ollama_host"])
    answer = ""
    for attempt in range(3):
        try:
            try:
                resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                                   options={"temperature": cfg["llm"].get("temperature", 0.2)}, think=False)
            except TypeError:
                resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                                   options={"temperature": cfg["llm"].get("temperature", 0.2)})
            answer = (resp["message"]["content"] or "").strip()
            # Fallback to thinking content if content empty
            if not answer:
                th = (resp["message"].get("thinking") or "").strip()
                if th:
                    # take last non-empty line
                    lines = [l for l in th.splitlines() if l.strip()]
                    answer = lines[-1].strip() if lines else ""
            if answer:
                break
        except Exception as e:
            answer = "I don't know based on the available college data."
            break
    sources = []
    seen = set()
    for h in hits:
        src = h.get("metadata", {}).get("source_path", "unknown")
        if src not in seen:
            seen.add(src)
            sources.append(src)
    return {"answer": answer, "sources": sources, "hits": hits}