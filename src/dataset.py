"""Validate YOLO dataset configuration and folder layout."""
from pathlib import Path
import yaml
from src.utils import project_root

def load_dataset_config(data_yaml=None):
    yaml_path = Path(data_yaml) if data_yaml else project_root() / "dataset" / "data.yaml"
    if not yaml_path.is_absolute():
        yaml_path = project_root() / yaml_path
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not isinstance(names, list) or not names:
        raise ValueError("data.yaml must contain a non-empty names list/mapping.")
    
    nc = int(data.get("nc", len(names)))
    if nc != len(names):
        raise ValueError(f"nc={nc}, but {len(names)} class names were found.")

    dataset_root = Path(data.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()

    for split in ("train", "val", "test"):
        if split not in data:
            raise ValueError(f"Missing '{split}' in {yaml_path}")
        images_dir = Path(data[split])
        if not images_dir.is_absolute():
            images_dir = dataset_root / images_dir
        if not images_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory not found: {images_dir}")
        label_dir = images_dir.parent / "labels"
        if not label_dir.is_dir():
            raise FileNotFoundError(f"{split} labels directory not found: {label_dir}")

    data["names"] = names
    data["nc"] = nc
    data["_yaml_path"] = str(yaml_path.resolve())
    data["_dataset_root"] = str(dataset_root)
    return data

def dataset_summary(data_yaml=None):
    data = load_dataset_config(data_yaml)
    summary = {"num_classes": data["nc"], "class_names": data["names"], "splits": {}}
    dataset_root = Path(data["_dataset_root"])
    
    for split in ("train", "val", "test"):
        images_dir = Path(data[split])
        if not images_dir.is_absolute():
            images_dir = dataset_root / images_dir
        labels = images_dir.parent / "labels"
        summary["splits"][split] = {
            "images": sum(p.suffix.lower() == ".jpg" for p in images_dir.iterdir() if p.is_file()),
            "labels": len(list(labels.glob("*.txt"))),
            "image_dir": str(images_dir),
            "label_dir": str(labels),
        }
    
    return summary

if __name__ == "__main__":
    from pprint import pprint
    pprint(dataset_summary())
