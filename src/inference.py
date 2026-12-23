"""Predict on a webcam, image, or video using the fine-tuned checkpoint."""
import cv2
from model import GestureDetector
from utils import load_config, resolve_path, project_root

def run_inference(source=None, weights_path=None, config_path=None, confidence=None):
    cfg = load_config(config_path)
    inf_cfg = cfg.get("inference", {})
    model_cfg = cfg.get("model", {})
    source = inf_cfg.get("source", 0) if source is None else source
    
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    elif isinstance(source, str):
        candidate = resolve_path(source)
        if candidate.exists():
            source = str(candidate)

    default_weights = resolve_path(
        f"{cfg['training'].get('project_dir', 'runs')}/"
        f"{cfg['training'].get('run_name', 'supersura_yolo26n_15class')}/weights/best.pt"
    )
    weights = weights_path or default_weights
    detector = GestureDetector(weights_path=weights)

    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        results = detector.predict(
            source=frame,
            imgsz=model_cfg.get("image_size", 800),
            conf=inf_cfg.get("confidence", 0.5) if confidence is None else confidence,
            save=False,
            verbose=False,
        )
        annotated_frame = results[0].plot()
        cv2.imshow("Hand Gesture Recognition", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference(weights_path=project_root() / "weights" / "best.pt")
