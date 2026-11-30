"""Train the mini GPT (Phase 5). Supports smoke test and resume."""
import os, sys, json, argparse, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model", "scratch", "architecture"))

import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import MiniGPT

CKPT_DIR = os.path.join(ROOT, "model", "scratch", "checkpoints")
LOG_DIR = os.path.join(ROOT, "model", "scratch", "logs")


class QADataset(Dataset):
    def __init__(self, path, tokenizer, block_size=128):
        self.block_size = block_size
        self.tokenizer = tokenizer
        self.examples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                text = f"Q: {r['question']}\nA: {r['answer']}"
                ids = tokenizer.encode(text).ids
                if len(ids) < 2:
                    continue
                # pad short sequences
                if len(ids) < block_size + 1:
                    ids = ids + [0] * (block_size + 1 - len(ids))
                # create at least one example per Q&A pair
                self.examples.append((ids[:block_size], ids[1:block_size+1]))

    def __len__(self):
        return len(self.examples)
    def __getitem__(self, idx):
        x, y = self.examples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="train on 100 pairs, few steps")
    ap.add_argument("--resume", type=str, default=None, help="checkpoint path to resume from")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-embd", type=int, default=256, help="Embedding dimension")
    ap.add_argument("--n-head", type=int, default=4, help="Attention heads")
    ap.add_argument("--n-layer", type=int, default=4, help="Transformer layers")
    ap.add_argument("--block-size", type=int, default=128, help="Context length")
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    tok_path = os.path.join(ROOT, "model", "tokenizer", "tokenizer.json")
    tokenizer = Tokenizer.from_file(tok_path)
    vocab_size = tokenizer.get_vocab_size()

    train_path = os.path.join(ROOT, "data", "training", "splits", "train.jsonl")
    val_path = os.path.join(ROOT, "data", "training", "splits", "val.jsonl")

    if not os.path.exists(train_path):
        print("ERROR: No training data found!")
        print("Run these first:")
        print("  python rag/crawler/crawler.py      # fetch Wikipedia data")
        print("  python scripts/build_qa_pairs.py    # generate Q&A pairs")
        print("  python scripts/split_data.py        # split into train/val/test")
        return

    if args.smoke:
        tmp = os.path.join(ROOT, "data", "training", "splits", "_smoke_train.jsonl")
        with open(train_path) as f, open(tmp, "w") as out:
            for i, line in enumerate(f):
                if i >= 100: break
                out.write(line)
        train_path = tmp
        if args.max_steps == 2000:
            args.max_steps = 50

    block_size = args.block_size
    train_ds = QADataset(train_path, tokenizer, block_size)
    val_ds = QADataset(val_path, tokenizer, block_size)

    if len(train_ds) == 0:
        print("ERROR: no training examples. Check data.")
        print("Run: python scripts/build_qa_pairs.py && python scripts/split_data.py")
        return

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, "train examples:", len(train_ds))

    model = MiniGPT(vocab_size=vocab_size, n_embd=args.n_embd, n_head=args.n_head, n_layer=args.n_layer, block_size=block_size).to(device)
    print(f"Model: {args.n_embd}d, {args.n_head}h, {args.n_layer}L, {block_size}ctx = {sum(p.numel() for p in model.parameters()):,} params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt.get("step", 0)
        print("Resumed from", args.resume, "step", start_step)

    model.train()
    step = start_step
    t0 = time.time()
    log_lines = []
    # Guard against infinite loop
    max_iterations = args.max_steps * 2
    iteration = 0
    while step < args.max_steps and iteration < max_iterations:
        iteration += 1
        for x, y in train_loader:
            if step >= args.max_steps:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                _, loss = model(x, y)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            step += 1
            if step % 10 == 0 or step == 1:
                elapsed = time.time() - t0
                msg = f"step {step}/{args.max_steps} loss {loss.item():.4f} elapsed {elapsed:.1f}s"
                print(msg, flush=True)
                log_lines.append(msg)
            if step % 50 == 0:
                ckpt_path = os.path.join(CKPT_DIR, f"ckpt_step{step}.pt")
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, ckpt_path)
                print("saved checkpoint", ckpt_path, flush=True)
    final_path = os.path.join(CKPT_DIR, "ckpt_final.pt")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, final_path)
    print("final checkpoint:", final_path, flush=True)
    with open(os.path.join(LOG_DIR, "train.log"), "a") as f:
        f.write("\n".join(log_lines) + "\n")
    print("Done. Total steps:", step, flush=True)

if __name__ == "__main__":
    main()