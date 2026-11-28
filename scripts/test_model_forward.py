"""Tiny test run: forward pass on MiniGPT to confirm code works."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model", "scratch", "architecture"))
import torch
from model import MiniGPT
from tokenizers import Tokenizer

tok = Tokenizer.from_file(os.path.join(ROOT, "model", "tokenizer", "tokenizer.json"))
text = "Data structures organize data efficiently."
ids = tok.encode(text).ids
x = torch.tensor([ids[:16]], dtype=torch.long)
m = MiniGPT(vocab_size=tok.get_vocab_size(), n_embd=384, n_head=6, n_layer=6, block_size=256)
logits, loss = m(x, x.clone())
print("input shape:", x.shape)
print("logits shape:", logits.shape)
print("loss:", float(loss))
print("params:", sum(p.numel() for p in m.parameters()))
# generate a few tokens
out = m.generate(x[:, :4], max_new_tokens=5)
print("generated ids:", out[0].tolist())
print("OK")