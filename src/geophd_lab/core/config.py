import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config() -> dict:
    settings = _load_yaml("settings.yaml")
    return {
        "memory": settings.get("memory", {}),
        "rag": settings.get("rag", {}),
        "agents": _load_yaml("agents.yaml"),
    }
