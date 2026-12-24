"""Load the SuperSura YOLO26n checkpoint and expose inference/training methods."""
from pathlib import Path
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# Default model repository and checkpoint file.
DEFAULT_REPO = "SuperSura/hand-gesture-yolo26n"
DEFAULT_FILE = "yolo26n_hand-gesture_12c_v1.pt"

def download_supersura_weights(repo_id=DEFAULT_REPO, filename=DEFAULT_FILE):
    # Download the pretrained weights from Hugging Face.
    return hf_hub_download(repo_id=repo_id, filename=filename)

class GestureDetector:
    def __init__(self, weights_path=None, repo_id=DEFAULT_REPO, filename=DEFAULT_FILE):
        # Use the provided weights or download the pretrained model.
        self.weights_path = str(weights_path) if weights_path else download_supersura_weights(repo_id, filename)
        if not Path(self.weights_path).is_file():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")
        
        # Load the YOLO model from the weights file.
        self.model = YOLO(self.weights_path)

    def train(self, **kwargs):
        return self.model.train(**kwargs)

    def validate(self, **kwargs):
        return self.model.val(**kwargs)

    def predict(self, source, **kwargs):
        return self.model.predict(source=source, **kwargs)

    @classmethod
    def from_config(cls, model_config):
        # Create a detector using the model configuration.
        return cls(
            weights_path=model_config.get("weights_path"),
            repo_id=model_config.get("repo_id", DEFAULT_REPO),
            filename=model_config.get("filename", DEFAULT_FILE),
        )

    @classmethod
    def from_weights(cls, weights_path: str):
        # Create a detector from a local weights file.
        return cls(weights_path)
