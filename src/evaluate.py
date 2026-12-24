"""Quantitative evaluation on the held-out test split."""
from model import GestureDetector
from utils import load_config, resolve_path, project_root

def evaluate(weights_path=None, config_path=None):
    # Load the project configuration.
    cfg = load_config(config_path)

    # Get the dataset, model, and evaluation configurations.
    data_yaml = resolve_path(cfg["data"]["yaml"])
    model_cfg = cfg.get("model", {})
    eval_cfg = cfg.get("evaluation", {})
    
    # Set the default path to the best model weights.
    default_weights = resolve_path(
        f"{cfg['training'].get('project_dir', 'runs')}/"
        f"{cfg['training'].get('run_name', 'supersura_yolo26n_15class')}/weights/best.pt"
    )

    # Use the provided weights or the default weights.
    weights = weights_path or default_weights

    # Load the trained model.
    detector = GestureDetector(weights_path=weights)
    
    # Set the evaluation arguments.
    kwargs = {
        "data": str(data_yaml),
        "split": "test",
        "imgsz": model_cfg.get("image_size", 800),
        "batch": eval_cfg.get("batch_size", 16),
        "conf": eval_cfg.get("confidence", 0.001),
        "plots": False,
    }
    
    # Evaluate the model on the test dataset.
    return detector.validate(**kwargs)

if __name__ == "__main__":
    # Run evaluation using the best model weights.
    evaluate(weights_path=project_root() / "weights" / "best.pt")
