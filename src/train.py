"""Fine-tune SuperSura's pretrained YOLO26n checkpoint on the 15-class dataset."""
from dataset import load_dataset_config
from model import GestureDetector
from utils import load_config, resolve_path, set_seed, ensure_directory

def train(config_path=None):
    # Load the project configuration.
    cfg = load_config(config_path)

    # Set the random seed for reproducibility.
    set_seed(cfg.get("project", {}).get("seed", 42))
    
    # Load and validate the dataset configuration.
    data_yaml = resolve_path(cfg["data"]["yaml"])
    dataset = load_dataset_config(data_yaml)

    # Initialize the model using the configuration.
    model_cfg = cfg.get("model", {})
    detector = GestureDetector.from_config(model_cfg)

    # Get the training configuration and output directory.
    train_cfg = cfg.get("training", {})
    project_dir = resolve_path(train_cfg.get("project_dir", "runs"))
    ensure_directory(project_dir)

    # Load the data augmentation settings.
    augmentation_cfg = cfg.get("augmentation", {})

    # Set the training arguments.
    kwargs = {
        "data": str(data_yaml),
        "epochs": train_cfg.get("epochs", 100),
        "imgsz": model_cfg.get("image_size", 800),
        "batch": train_cfg.get("batch_size", 16),
        "workers": train_cfg.get("workers", 4),
        "patience": train_cfg.get("patience", 20),
        "project": str(project_dir),
        "name": train_cfg.get("run_name", "supersura_yolo26n_15class"),
        "pretrained": train_cfg.get("pretrained", True),
        "save": train_cfg.get("save", True),
        "plots": train_cfg.get("plots", False),
        **augmentation_cfg,
    }
    
    # Set the training device if specified.
    if train_cfg.get("device") is not None:
        kwargs["device"] = train_cfg["device"]

    # Display the model and dataset information before training.
    print(f"Starting from SuperSura checkpoint: {detector.weights_path}")
    print(f"Fine-tuning for {dataset['nc']} target classes: {dataset['names']}")
    
    # Start model training.
    return detector.train(**kwargs)

if __name__ == "__main__":
    # Run the training process.
    train()
