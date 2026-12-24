"""Shared project utilities."""
from pathlib import Path
import random
import yaml

def project_root() -> Path:
    # Get the project root directory.
    return Path(__file__).resolve().parents[1]

def load_config(config_path=None) -> dict:
    # Set the path to the configuration file.
    path = Path(config_path) if config_path else project_root() / "configs" / "config.yaml"
    if not path.is_absolute():
        path = project_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    # Load the configuration from the YAML file.
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Add the project root path to the configuration.
    cfg["_project_root"] = str(project_root())
    
    return cfg

def resolve_path(value) -> Path:
    # Convert the given path to an absolute path if needed.
    path = Path(value)
    return path if path.is_absolute() else project_root() / path

def set_seed(seed: int = 42) -> None:
    # Set the random seed for Python.
    random.seed(seed)

    # Set the random seed for NumPy if it is installed.
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    # Set the random seed for PyTorch if it is installed.
    try:
        import torch
        torch.manual_seed(seed)

        # Set the random seed for all available CUDA devices.
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def ensure_directory(path) -> Path:
    # Create the directory if it does not exist.
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
