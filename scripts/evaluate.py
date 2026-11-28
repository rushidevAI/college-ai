"""Evaluate the agent on the test split and compare to baseline."""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="ready_rag")
    args = ap.parse_args()

    # Reuse eval harness but on test split
    test_path = os.path.join(ROOT, "data", "training", "splits", "test.jsonl")
    qs = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()]
    # Convert to eval format: question, expected (answer substring), source_contains (optional)
    from rag.vector_db import ChromaStore
    from rag.retrieval import search
    from rag.generation import generate
    store = ChromaStore()
    results = []
    passed = 0
    for q in qs:
        hits = search(store, q["question"], user_role="student", user_id="")
        res = generate(q["question"], hits, role="student")
        ans = res["answer"].lower()
        # check if answer contains key words from expected answer
        exp_words = [w for w in q["answer"].lower().split() if len(w) > 4][:3]
        ok = any(w in ans for w in exp_words) if exp_words else True
        # also accept "i don't know" for unknown? Here all have answers
        if ok:
            passed += 1
        results.append({"question": q["question"], "ok": ok, "answer": res["answer"][:200]})
        print(f"[{q.get('id','?')}] {'PASS' if ok else 'FAIL'} :: {q['question'][:50]}")

    score = round(100 * passed / len(qs), 1) if qs else 0
    print(f"\nScore: {passed}/{len(qs)} = {score}%")

    out_dir = os.path.join(ROOT, "evaluation", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"eval_{args.version}_{int(time.time())}.json")
    json.dump({"version": args.version, "total": len(qs), "passed": passed, "score": score, "results": results},
              open(out_path, "w"), indent=2)
    print("Saved:", out_path)

    # Compare to baseline
    baseline_path = os.path.join(ROOT, "model", "exports", "current", "baseline.json")
    if os.path.exists(baseline_path):
        base = json.load(open(baseline_path))
        print(f"Baseline: {base.get('score')}%  ->  New: {score}%")

if __name__ == "__main__":
    main()