"""Fine-tune a ready model with LoRA (practical path, Phase 5)."""
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model
    from datasets import Dataset

    base = args.base_model
    print("Base model:", base)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, torch_dtype="auto", device_map="auto")

    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                          target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    try:
        model = get_peft_model(model, lora_cfg)
    except Exception as e:
        print("LoRA target_modules fallback:", e)
        lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Load data
    train_path = os.path.join(ROOT, "data", "training", "splits", "train.jsonl")
    rows = [json.loads(l) for l in open(train_path, encoding="utf-8") if l.strip()]
    if args.smoke:
        rows = rows[:20]

    def fmt(r):
        return tok.apply_chat_template(
            [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}],
            tokenize=False, add_generation_prompt=False)

    texts = [fmt(r) for r in rows]

    def tok_fn(batch):
        out = tok(batch["text"], truncation=True, max_length=256, padding="max_length")
        out["labels"] = out["input_ids"].copy()
        return out

    ds = Dataset.from_dict({"text": texts}).map(tok_fn, batched=True, remove_columns=["text"])

    out_dir = os.path.join(ROOT, "model", "finetune", "adapters", "run_" + str(int(__import__("time").time())))
    os.makedirs(out_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=5,
        save_steps=50,
        fp16=False,
        bf16=False,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ds)
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print("Adapter saved to", out_dir)

    # Log run
    log_path = os.path.join(ROOT, "model", "finetune", "logs", "runs.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps({"base": base, "epochs": args.epochs, "lr": args.lr,
                            "samples": len(rows), "out_dir": out_dir}) + "\n")

if __name__ == "__main__":
    main()