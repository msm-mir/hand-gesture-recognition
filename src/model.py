"""Load the SuperSura YOLO26n checkpoint and expose inference/training methods."""
from pathlib import Path
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

DEFAULT_REPO = "SuperSura/hand-gesture-yolo26n"
DEFAULT_FILE = "yolo26n_hand-gesture_12c_v1.pt"

def download_supersura_weights(repo_id=DEFAULT_REPO, filename=DEFAULT_FILE):
    """Download/cache the official checkpoint from Hugging Face."""
    return hf_hub_download(repo_id=repo_id, filename=filename)

