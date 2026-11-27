"""GPU check for PC (and Colab)."""
import sys

def main():
    # torch
    try:
        import torch
        print("torch:", torch.__version__)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("device:", torch.cuda.get_device_name(0))
            print("vram GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
    except Exception as e:
        print("torch error:", e)

    # Ollama
    try:
        import ollama
        models = ollama.list()
        print("ollama models:", [m.model for m in getattr(models, "models", [])])
    except Exception as e:
        print("ollama error:", e)

    # Chroma
    try:
        import chromadb
        print("chromadb:", chromadb.__version__)
    except Exception as e:
        print("chromadb error:", e)

    # sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer
        print("sentence-transformers: ok")
    except Exception as e:
        print("sentence-transformers error:", e)

    print("python:", sys.version)

if __name__ == "__main__":
    main()