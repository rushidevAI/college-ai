"""Split Q&A pairs into train/val/test with leak check."""
import os, sys, json, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    src = os.path.join(ROOT, "data", "training", "qa_pairs", "qa_pairs.jsonl")
    rows = []
    for line in open(src, encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    # dedup by question
    seen = set()
    uniq = []
    for r in rows:
        key = r["question"].lower().strip()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    print("Total unique pairs:", len(uniq))

    random.seed(42)
    random.shuffle(uniq)
    n = len(uniq)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train = uniq[:n_train]
    val = uniq[n_train:n_train+n_val]
    test = uniq[n_train+n_val:]

    out_dir = os.path.join(ROOT, "data", "training", "splits")
    os.makedirs(out_dir, exist_ok=True)
    for name, data in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # leak check
    def qset(data): return set(r["question"].lower().strip() for r in data)
    tr, va, te = qset(train), qset(val), qset(test)
    leaks = (tr & va) | (tr & te) | (va & te)
    report = {
        "total_unique": len(uniq),
        "train": len(train), "val": len(val), "test": len(test),
        "leaks": len(leaks),
        "leak_examples": list(leaks)[:5],
    }
    with open(os.path.join(out_dir, "split_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()