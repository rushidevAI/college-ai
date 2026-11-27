"""College Agent configuration package."""
import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _detect_env():
    env = os.environ.get("COLLEGE_AI_ENV")
    if env in ("pc", "colab"):
        return env
    # Auto-detect Colab
    if os.path.exists("/content") or "COLAB" in os.environ.get("PWD", ""):
        return "colab"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except Exception:
        return "pc"


def load_yaml(name):
    with open(os.path.join(ROOT, "config", name), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths():
    cfg = load_yaml("paths.yaml")
    active = cfg.get("active", "pc")
    detected = _detect_env()
    if detected in cfg:
        active = detected
    env_override = os.environ.get("COLLEGE_AI_ENV")
    if env_override in cfg:
        active = env_override
    return cfg[active], active


def settings():
    return load_yaml("settings.yaml")