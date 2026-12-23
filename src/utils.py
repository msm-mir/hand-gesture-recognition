"""Shared project utilities."""
from pathlib import Path
import random
import yaml

def project_root() -> Path:
    return Path(__file__).resolve().parents[1]

