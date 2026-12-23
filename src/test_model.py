"""Qualitative smoke test: predict on the test images."""
from pathlib import Path
import yaml
from src.model import GestureDetector
from src.utils import load_config, resolve_path, project_root

def test_model(weights_path=None, config_path=None):
    cfg = load_config(config_path)
    data_yaml = resolve_path(cfg["data"]["yaml"])
    model_cfg = cfg.get("model", {})
    inf_cfg = cfg.get("inference", {})
    
    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    dataset_root = Path(data.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()
    test_dir = Path(data["test"])
    if not test_dir.is_absolute():
        test_dir = dataset_root / test_dir
    
    images = sorted(p for p in test_dir.iterdir() if p.suffix.lower() == ".jpg")
    if not images:
        raise FileNotFoundError(f"No images found in {test_dir}")

    default_weights = resolve_path(
        f"{cfg['training'].get('project_dir', 'runs')}/"
        f"{cfg['training'].get('run_name', 'supersura_yolo26n_15class')}/weights/best.pt"
    )
    weights = weights_path or default_weights
    detector = GestureDetector(weights_path=weights)

    kwargs = {
        "source": [str(p) for p in images],
        "imgsz": model_cfg.get("image_size", 800),
        "conf": inf_cfg.get("confidence", 0.5),
        "save": False,
    }

    return detector.predict(**kwargs)

if __name__ == "__main__":
    test_model(project_root() / "weights" / "best.pt")
