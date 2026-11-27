"""College Agent configuration package."""
import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yaml(name):
    with open(os.path.join(ROOT, "config", name), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths():
    cfg = load_yaml("paths.yaml")
    env = cfg.get("active", "pc")
    return cfg[env], env


def settings():
    return load_yaml("settings.yaml")