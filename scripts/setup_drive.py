"""Set up Google Drive folders for Colab. Run on Colab after mounting Drive."""
import os, sys

def main():
    drive_base = "/content/drive/MyDrive/college-ai"
    folders = [
        "data/college/academics",
        "data/college/exams",
        "data/college/students",
        "data/college/faculty",
        "data/college/finance",
        "data/college/library",
        "data/college/events",
        "data/college/notices",
        "data/external/wikipedia/raw",
        "data/external/wikipedia/cleaned",
        "data/external/wikipedia/metadata",
        "data/training/raw",
        "data/training/cleaned",
        "data/training/qa_pairs",
        "data/training/splits",
        "model/tokenizer",
        "model/scratch/architecture",
        "model/scratch/checkpoints",
        "model/scratch/logs",
        "model/finetune/base_model",
        "model/finetune/adapters",
        "model/finetune/checkpoints",
        "model/finetune/logs",
        "model/exports/v1",
        "model/exports/v2",
        "model/exports/current",
        "evaluation/test_questions",
        "evaluation/results",
        "logs/queries",
        "logs/failures",
        "logs/access",
        "archive",
        "database/schema",
        "database/migrations",
        "database/backups",
    ]
    created = 0
    for f in folders:
        path = os.path.join(drive_base, f)
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            created += 1
    print(f"Created {created} folders. Base: {drive_base}")
    print("Drive contents:", os.listdir(drive_base) if os.path.exists(drive_base) else "BASE NOT FOUND")

    # Check what exists
    for name in ["data", "model"]:
        p = os.path.join(drive_base, name)
        print(f"  {name}/: {'EXISTS' if os.path.exists(p) else 'MISSING'}")

if __name__ == "__main__":
    main()