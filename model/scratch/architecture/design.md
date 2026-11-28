# Mini GPT Design (from scratch)

## Goal
A small GPT-style language model (10M-50M params) trained on college data,
for learning the "from scratch" path. Not for replacing the ready Ollama model.

## Architecture
- Type: Decoder-only Transformer (GPT)
- Layers (n_layer): 6
- Attention heads (n_head): 6
- Embedding dim (n_embd): 384
- Context length (block_size): 256
- Vocab size: ~2600 (from trained tokenizer)
- Dropout: 0.1
- Activation: GELU
- LayerNorm before attention (pre-norm)
- Weight tying: token embedding == lm_head

## Parameter estimate
n_embd=384, n_layer=6, n_head=6, head_dim=64
- Token emb: 384 * 2600 = ~0.996M
- Per block: attn (4*384^2=0.59M) + mlp (8*384^2=1.18M) + norms (~0.001M) = ~1.77M
- 6 blocks: ~10.6M
- Total: ~12M parameters (within 10M-50M target)

## Training
- Optimizer: AdamW (lr 3e-4, betas 0.9/0.95, wd 0.1)
- Scheduler: cosine with warmup (100 steps)
- Batch size: 16 (gradient accumulation 4 on 6GB GPU)
- Max steps: 5000 (test run 200 steps on PC)
- Mixed precision: fp16/bf16 on CUDA

## Data
- Train: data/training/splits/train.jsonl (Q&A formatted as "Q: ...\nA: ...")
- Val: val.jsonl
- Tokenizer: model/tokenizer/tokenizer.json

## Files
- model.py: PyTorch implementation
- train.py: training loop (to be added in Phase 5)
- checkpoints/: saved weights