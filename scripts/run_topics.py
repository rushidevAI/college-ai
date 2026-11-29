"""Run train_loop with a predefined list of topics."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

topics = [
    "Data structure",
    "Hash table",
    "Binary search tree",
    "Machine learning",
    "Operating system",
    "Array (data structure)",
    "Linked list",
    "Binary tree",
    "Neural network",
    "Process (computing)",
]

# Import and call train_loop main with these topics
import argparse
sys.argv = ["train_loop.py", "--topics"] + topics + ["--max-topics", "10", "--skip-train"]
import train_loop
train_loop.main()