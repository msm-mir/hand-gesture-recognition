"""Validate YOLO dataset configuration and folder layout."""
from pathlib import Path
import yaml
from utils import project_root

def load_dataset_config(data_yaml=None):
    # Set the path to the dataset YAML file.
    yaml_path = Path(data_yaml) if data_yaml else project_root() / "dataset" / "data.yaml"
    if not yaml_path.is_absolute(): # Convert relative paths to absolute paths.
        yaml_path = project_root() / yaml_path
    if not yaml_path.is_file(): # Check if the YAML file exists.
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    
    # Load the dataset configuration from the YAML file.
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # Get the class names from the configuration.
    names = data.get("names")
    if isinstance(names, dict): # Convert class names from a dictionary to a list.
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not isinstance(names, list) or not names: # Check if the class names are valid.
        raise ValueError("data.yaml must contain a non-empty names list/mapping.")
    
    # Get the number of classes
    nc = int(data.get("nc", len(names)))
    if nc != len(names): # Check if it matches the class names.
        raise ValueError(f"nc={nc}, but {len(names)} class names were found.")

    # Get the dataset root directory.
    dataset_root = Path(data.get("path", "dataset"))
    if not dataset_root.is_absolute():
        dataset_root = dataset_root.resolve()

    # Check the image and label directories for each dataset split.
    for split in ("train", "val", "test"):
        if split not in data:
            raise ValueError(f"Missing '{split}' in {yaml_path}")
        
        # Get the image directory for the current split.
        images_dir = Path(data[split])
        if not images_dir.is_absolute():
            images_dir = dataset_root / images_dir
        if not images_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory not found: {images_dir}")
        
        # Find the corresponding labels directory.
        label_dir = images_dir.parent / "labels"
        if not label_dir.is_dir():
            raise FileNotFoundError(f"{split} labels directory not found: {label_dir}")

    # Store the processed class information and resolved paths.
    data["names"] = names
    data["nc"] = nc
    data["_yaml_path"] = str(yaml_path.resolve())
    data["_dataset_root"] = str(dataset_root)
    
    return data

def dataset_summary(data_yaml=None):
    # Load the dataset configuration.
    data = load_dataset_config(data_yaml)
    dataset_root = Path(data["_dataset_root"])
    
    # Create a dictionary to store the dataset summary.
    summary = {"num_classes": data["nc"], "class_names": data["names"], "splits": {}}
    
    # Count images and labels in each dataset split.
    for split in ("train", "val", "test"):
        # Get the image directory for the current split.
        images_dir = Path(data[split])
        if not images_dir.is_absolute():
            images_dir = dataset_root / images_dir
        
        # Get the corresponding labels directory.
        labels = images_dir.parent / "labels"

        # Store the file counts and directory paths.
        summary["splits"][split] = {
            "images": sum(p.suffix.lower() == ".jpg" for p in images_dir.iterdir() if p.is_file()),
            "labels": len(list(labels.glob("*.txt"))),
            "image_dir": str(images_dir),
            "label_dir": str(labels),
        }
    
    return summary

if __name__ == "__main__":
    # Print the dataset summary in a readable format.
    from pprint import pprint
    pprint(dataset_summary())
