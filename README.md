# College Agent

A personal AI agent for college work: notes, lectures, assignments, and Q&A over your own
materials. Runs on a 6 GB GPU PC (Ollama) and scales to a Colab T4 for heavy jobs.

## Layout

```
college-ai/
├── config/          # paths, settings, roles
├── notebooks/       # Colab notebooks
├── scripts/         # runnable files: train, ask, build_index
├── requirements.txt
├── .gitignore
└── README.md
```

## Environments

- **PC (6 GB GPU)**: writing code, small tests, embeddings, OCR, running agent via Ollama.
- **Colab (T4, 16 GB)**: training, big batch jobs (video transcription, embedding thousands of pages).
- **GitHub**: code.
- **Google Drive**: data, checkpoints, models.

Rule: code travels through GitHub, big files travel through Drive.

## Setup (PC)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## GPU check

```bash
python scripts/check_gpu.py
```