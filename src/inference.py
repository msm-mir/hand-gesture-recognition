"""Predict on a webcam, image, or video using the fine-tuned checkpoint."""
import cv2
from pathlib import Path
from model import GestureDetector
from utils import load_config, resolve_path, project_root

def run_inference(source=None, weights_path=None, config_path=None, confidence=None):
    # Load the project configuration.
    cfg = load_config(config_path)
    model_cfg = cfg.get("model", {})
    inf_cfg = cfg.get("inference", {})

    # Set the default input source.
    source = inf_cfg.get("source", 0) if source is None else source
    
    # Convert a numeric string to a webcam index.
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    
    # Resolve the path if the source is a file.
    elif isinstance(source, str):
        source = resolve_path(source)
        if not source.is_file():
            raise FileNotFoundError(f"Input source not found: {source}")
        source = str(source)

    # Set the default path to the best model weights.
    default_weights = resolve_path(
        f"{cfg['training'].get('project_dir', 'runs')}/"
        f"{cfg['training'].get('run_name', 'supersura_yolo26n_15class')}/weights/best.pt"
    )

    # Use the provided weights or the default weights.
    weights = weights_path or default_weights

    # Load the trained model.
    detector = GestureDetector(weights_path=weights)

    # Set the prediction arguments.
    kwargs = {
        "imgsz": model_cfg.get("image_size", 800),
        "conf": inf_cfg.get("confidence", 0.5) if confidence is None else confidence,
        "save": False,
        "verbose": False,
    }

    # Process a single image.
    if isinstance(source, str) and Path(source).suffix.lower() == ".jpg":
        results = detector.predict(source=source, **kwargs)
        annotated_frame = results[0].plot()

        # Display the prediction result.
        cv2.imshow("Hand Gesture Recognition", annotated_frame)
        cv2.waitKey(0)
    else:
        # Open the webcam or video file.
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open input source: {source}")

        # Read and process frames while the source is open.
        while cap.isOpened():
            success, frame = cap.read()
            if not success: # Stop if a frame cannot be read.
                break

            # Flip webcam frames horizontally to remove the mirror effect.
            if isinstance(source, int):
                frame = cv2.flip(frame, 1)

            # Run object detection on the current frame.
            results = detector.predict(source=frame, **kwargs)

            # Draw bounding boxes and class names on the frame.
            annotated_frame = results[0].plot()

            # Display the annotated frame.
            cv2.imshow("Hand Gesture Recognition", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"): # Stop the program when the 'q' key is pressed.
                break

        # Release the source.
        cap.release()

    # Close all OpenCV windows.
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Run inference using the best model weights.
    run_inference(weights_path=project_root() / "weights" / "best.pt")
