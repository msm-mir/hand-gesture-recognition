"""Shared project utilities."""
from pathlib import Path
import random
import yaml

def project_root() -> Path:
    return Path(__file__).resolve().parents[1]

def load_config(config_path=None) -> dict:
    path = Path(config_path) if config_path else project_root() / "configs" / "config.yaml"
    if not path.is_absolute():
        path = project_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg["_project_root"] = str(project_root())
    return cfg

def resolve_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root() / path

