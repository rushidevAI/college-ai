"""Ask the trained scratch (mini GPT) model directly."""
import os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model", "scratch", "architecture"))

from tokenizers import Tokenizer
from model import MiniGPT

def main():
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is a data structure?"

    tok = Tokenizer.from_file(os.path.join(ROOT, "model", "tokenizer", "tokenizer.json"))
    ckpt_path = os.path.join(ROOT, "model", "scratch", "checkpoints", "ckpt_final.pt")

    if not os.path.exists(ckpt_path):
        print("No trained model found. Run: python scripts/train.py --max-steps 2000")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    import argparse
    # Defaults match training defaults; override via env
    # Read from config.env if available
    env_path = os.path.join(ROOT, "model", "scratch", "config.env")
    if os.path.exists(env_path):
        for line in open(env_path):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                os.environ[k] = v
    n_embd = int(os.environ.get("SCRATCH_N_EMBD", "256"))
    n_head = int(os.environ.get("SCRATCH_N_HEAD", "4"))
    n_layer = int(os.environ.get("SCRATCH_N_LAYER", "4"))
    block_size = int(os.environ.get("SCRATCH_BLOCK_SIZE", "128"))
    model = MiniGPT(vocab_size=tok.get_vocab_size(), n_embd=n_embd, n_head=n_head, n_layer=n_layer, block_size=block_size)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt = f"Q: {question}\nA:"
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids])
    out = model.generate(x, max_new_tokens=80, temperature=0.7)
    generated = tok.decode(out[0].tolist())
    # Extract only the answer part
    if "A:" in generated:
        answer = generated.split("A:", 1)[1].strip()
    else:
        answer = generated
    print("Question:", question)
    print("Answer:", answer)

if __name__ == "__main__":
    main()