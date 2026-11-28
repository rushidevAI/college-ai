"""Persistent queue and visited set for crash-safe crawling."""
import os, json

BASE = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = BASE


def _path(name):
    d = os.path.join(STATE_DIR, name)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "state.json")


def load_queue():
    p = _path("queue")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_queue(q):
    p = _path("queue")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(q, f, indent=2)


def load_visited():
    p = _path("visited")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_visited(v):
    p = _path("visited")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(sorted(v), f, indent=2)