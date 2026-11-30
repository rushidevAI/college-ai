"""Improve the scratch model: crawl 50+ topics, clean data, train bigger model."""
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000, help="Training steps")
    ap.add_argument("--n-embd", type=int, default=384, help="Embedding dim (384=25M params)")
    ap.add_argument("--n-head", type=int, default=6, help="Attention heads")
    ap.add_argument("--n-layer", type=int, default=6, help="Transformer layers")
    ap.add_argument("--block-size", type=int, default=256, help="Context length")
    ap.add_argument("--batch-size", type=int, default=2, help="Batch size (keep low for 6GB)")
    ap.add_argument("--skip-crawl", action="store_true", help="Skip crawling")
    ap.add_argument("--skip-train", action="store_true", help="Skip training")
    args = ap.parse_args()

    est_params = args.n_embd * (4 * args.n_embd * args.n_layer + args.n_embd * 4) + args.n_embd * 3000
    print(f"Model config: {args.n_embd}d, {args.n_head}h, {args.n_layer}L, {args.block_size}ctx")
    print(f"Estimated params: ~{est_params/1e6:.1f}M")
    print(f"Training steps: {args.steps}")
    print(f"Batch size: {args.batch_size}")

    # Step 1: Crawl
    if not args.skip_crawl:
        print("\n[1/5] Running Wikipedia crawler (50+ topics)...")
        os.system(f'"{sys.executable}" rag/crawler/crawler.py')
    else:
        print("\n[1/5] Skipping crawl")

    # Step 2: Build index
    print("\n[2/5] Building search index...")
    os.system(f'"{sys.executable}" scripts/build_index.py')

    # Step 3: Generate Q&A pairs
    print("\n[3/5] Generating Q&A pairs...")
    os.system(f'"{sys.executable}" scripts/build_qa_pairs.py')

    # Step 4: Clean and deduplicate
    print("\n[4/5] Cleaning and deduplicating Q&A pairs...")
    qa_path = os.path.join(ROOT, "data", "training", "qa_pairs", "qa_pairs.jsonl")
    if os.path.exists(qa_path):
        seen = set()
        unique = []
        for line in open(qa_path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                key = r["question"].lower().strip()
                if key in seen:
                    continue
                seen.add(key)
                # Skip empty or very short answers
                if len(r.get("answer", "")) < 10:
                    continue
                unique.append(r)
            except Exception:
                continue
        # Rewrite deduplicated
        with open(qa_path, "w", encoding="utf-8") as f:
            for r in unique:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {len(unique)} unique Q&A pairs (after dedup)")
    os.system(f'"{sys.executable}" scripts/split_data.py')

    # Step 5: Train
    if not args.skip_train:
        print("\n[5/5] Training bigger model...")
        cmd = (f'"{sys.executable}" scripts/train.py --max-steps {args.steps} '
               f'--n-embd {args.n_embd} --n-head {args.n_head} --n-layer {args.n_layer} '
               f'--block-size {args.block_size} --batch-size {args.batch_size}')
        print(f"  Command: {cmd}")
        os.system(cmd)
        # Save env vars for ask_scratch.py
        env_path = os.path.join(ROOT, "model", "scratch", "config.env")
        with open(env_path, "w") as f:
            f.write(f"SCRATCH_N_EMBD={args.n_embd}\n")
            f.write(f"SCRATCH_N_HEAD={args.n_head}\n")
            f.write(f"SCRATCH_N_LAYER={args.n_layer}\n")
            f.write(f"SCRATCH_BLOCK_SIZE={args.block_size}\n")
        print(f"  Saved model config to {env_path}")
    else:
        print("\n[5/5] Skipping training (--skip-train)")

    print("\nDone! Run: python scripts/ask_scratch.py 'your question'")

if __name__ == "__main__":
    main()