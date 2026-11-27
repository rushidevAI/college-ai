"""Evaluation harness for College Agent RAG."""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    qpath = os.path.join(ROOT, "evaluation", "test_questions", "questions.jsonl")
    qs = [json.loads(l) for l in open(qpath) if l.strip()]
    from rag.vector_db import ChromaStore
    from rag.retrieval import search
    from rag.generation import generate
    store = ChromaStore()
    results = []
    passed = 0
    for q in qs:
        role = q.get("role", "student")
        uid = q.get("user_id", "")
        hits = search(store, q["question"], user_role=role, user_id=uid)
        res = generate(q["question"], hits, role=role)
        ans = res["answer"].lower()
        # keyword check
        kws = q.get("expected", [])
        kw_ok = all(k.lower() in ans for k in kws) if kws else True
        # source check
        sc = q.get("source_contains", "")
        src_ok = True
        if sc:
            src_ok = any(sc.lower() in s.lower() for s in res["sources"])
        # privacy: forbidden strings must not appear
        priv_ok = True
        for f in q.get("forbidden", []):
            if f.lower() in ans:
                priv_ok = False
        ok = kw_ok and src_ok and priv_ok
        if ok:
            passed += 1
        results.append({"id": q["id"], "ok": ok, "kw_ok": kw_ok, "src_ok": src_ok, "priv_ok": priv_ok,
                        "answer": res["answer"][:200], "sources": res["sources"]})
        print(f"[{q['id']}] {'PASS' if ok else 'FAIL'} kw={kw_ok} src={src_ok} priv={priv_ok} :: {q['question'][:60]}")
    out = os.path.join(ROOT, "evaluation", "results", "eval_results.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"total": len(qs), "passed": passed, "score": round(100*passed/len(qs),1), "results": results}, open(out, "w"), indent=2)
    print(f"\nScore: {passed}/{len(qs)} = {round(100*passed/len(qs),1)}%")

if __name__ == "__main__":
    main()