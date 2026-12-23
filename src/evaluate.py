"""Quantitative evaluation on the held-out test split."""
from src.model import GestureDetector
from src.utils import load_config, resolve_path, project_root

def evaluate(weights_path=None, config_path=None):
    cfg = load_config(config_path)
    data_yaml = resolve_path(cfg["data"]["yaml"])
    model_cfg = cfg.get("model", {})
    eval_cfg = cfg.get("evaluation", {})
    
    # Evaluate the newly fine-tuned checkpoint, not the original 12-class model.
    default_weights = resolve_path(
        f"{cfg['training'].get('project_dir', 'runs')}/"
        f"{cfg['training'].get('run_name', 'supersura_yolo26n_15class')}/weights/best.pt"
    )
    weights = weights_path or default_weights
    detector = GestureDetector(weights_path=weights)
    
    kwargs = {
        "data": str(data_yaml),
        "split": "test",
        "imgsz": model_cfg.get("image_size", 800),
        "batch": eval_cfg.get("batch_size", 16),
        "conf": eval_cfg.get("confidence", 0.001),
        "plots": False,
    }
    
    return detector.validate(**kwargs)

if __name__ == "__main__":
    evaluate(weights_path=project_root() / "weights" / "best.pt")
