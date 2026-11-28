"""Train a BPE tokenizer on the cleaned corpus."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main():
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.processors import TemplateProcessing

    corpus = os.path.join(ROOT, "data", "training", "cleaned", "corpus.txt")
    out_dir = os.path.join(ROOT, "model", "tokenizer")
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    trainer = BpeTrainer(vocab_size=4000, min_frequency=2, special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"])
    tokenizer.train(files=[corpus], trainer=trainer)
    tokenizer.decoder = ByteLevelDecoder()
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))
    # Save vocab size info
    with open(os.path.join(out_dir, "info.txt"), "w") as f:
        f.write(f"vocab_size: {tokenizer.get_vocab_size()}\n")
    print("Tokenizer trained. Vocab size:", tokenizer.get_vocab_size())
    # Test
    enc = tokenizer.encode("Data structures organize data efficiently.")
    print("Sample tokens:", enc.tokens[:10])

if __name__ == "__main__":
    main()