# Hand Gesture Recognition

A deep learning-based hand gesture detection system powered by YOLO26. The project fine-tunes a pretrained SuperSura YOLO26n model on a custom 15-class dataset and supports inference on images, videos, and live webcam streams.

## Overview

This project implements a hand gesture detection system using **YOLO26n** and the Ultralytics framework.

It uses a pretrained model from [SuperSura](https://huggingface.co/SuperSura/hand-gesture-yolo26n), originally trained on the HaGRID dataset, and fine-tunes it on a custom dataset containing 15 hand gesture classes.

The project provides a modular workflow for dataset validation, model training, evaluation, and inference.

### Features

- Fine-tuning a pretrained YOLO26n model using transfer learning.
- Custom dataset with 15 hand gesture classes.
- YOLO-format bounding box annotations.
- Configurable training and data augmentation settings.
- Model evaluation on a held-out test dataset.
- Inference on images, video files, and live webcam streams.
- Configurable confidence threshold and image size.
- Automatic downloading of pretrained weights from Hugging Face.

## Supported Gestures

The model is trained to detect the following 15 hand gestures:

| # | Gesture |
|---|---|
| 1 | Come Here |
| 2 | Fingers Crossed |
| 3 | Hush |
| 4 | Knocking Fist |
| 5 | OK |
| 6 | Pinching |
| 7 | Pointing |
| 8 | Rock On |
| 9 | Shaka |
| 10 | Steepling Hands |
| 11 | Stop |
| 12 | Thumbs Down |
| 13 | Thumbs Up |
| 14 | Victory |
| 15 | Wave |

## Project Structure

```text
hand-gesture-recognition/
│
├── configs/
│   └── config.yaml
│
├── src/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
│
├── .gitignore
└── README.md
```

### Source Code

| File | Description |
|---|---|
| `dataset.py` | Loads and validates the dataset configuration and directory structure. |
| `model.py` | Downloads, loads, and provides an interface for the YOLO26 model. |
| `utils.py` | Contains shared utilities for configuration loading, path resolution, random seed setting, and directory management. |
| `train.py` | Fine-tunes the pretrained model on the custom dataset. |
| `evaluate.py` | Evaluates the trained model on the test split. |
| `inference.py` | Runs predictions on images, videos, or webcam streams. |

## Requirements

- Python
- PyTorch
- Ultralytics
- OpenCV
- Hugging Face Hub
- PyYAML

Make sure PyTorch is installed with a build compatible with your hardware and CUDA setup, if applicable.

## Dataset Preparation

The model is trained on a custom dataset containing 15 hand gesture classes.

The dataset follows the YOLO object detection format, with separate directories for images and labels.

Each image has a corresponding `.txt` annotation file containing bounding box coordinates and class IDs.

The expected dataset structure is:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

The `data.yaml` file defines the dataset paths, number of classes, and class names.

Example:

```yaml
path: dataset

train: train/images
val: valid/images
test: test/images

nc: 15

names:
  0: come_here
  1: fingers_crossed
  2: hush
  3: knocking_fist
  4: ok
  5: pinching
  6: pointing
  7: rock_on
  8: shaka
  9: steepling_hands
  10: stop
  11: thumbs_down
  12: thumbs_up
  13: victory
  14: wave
```

**Note:** The dataset is not included in this repository. You must provide your own dataset and configure its paths in `dataset/data.yaml`.

## Configuration

The project settings are managed through:

```text
configs/config.yaml
```

This file contains the main configuration sections:

| Section | Description |
|---|---|
| `project` | Project name and random seed. |
| `data` | Path to the dataset YAML file. |
| `model` | Pretrained model repository, checkpoint filename, and image size. |
| `augmentation` | Data augmentation parameters. |
| `training` | Training parameters such as epochs, batch size, workers, and patience. |
| `evaluation` | Test evaluation settings. |
| `inference` | Prediction confidence threshold and default input source. |

You can modify these settings according to your dataset and hardware resources without changing the source code.

## Training

The project uses transfer learning by starting from SuperSura's pretrained YOLO26n checkpoint and fine-tuning it on the custom dataset.

Run the following command from the project root:

```bash
python src/train.py
```

The pretrained weights are automatically downloaded from Hugging Face when they are not provided locally.

The default training configuration includes:

| Parameter | Value |
|---|---:|
| Model | YOLO26n |
| Image Size | 800 |
| Epochs | 100 |
| Batch Size | 16 |
| Workers | 4 |
| Patience | 20 |
| Pretrained | True |

Training outputs are saved under:

```text
runs/
└── supersura_yolo26n_15class/
    └── weights/
        └── best.pt
```

The best checkpoint can be copied to the `weights/` directory for evaluation and inference using the provided script entry points.

## Evaluation

To evaluate the trained model on the test dataset, place the trained checkpoint at:

```text
weights/best.pt
```

Then run:

```bash
python src/evaluate.py
```

The evaluation process reports standard object detection metrics, including:

- Precision
- Recall
- mAP@50
- mAP@50-95

The evaluation uses the test split defined in `dataset/data.yaml`.

## Inference

The project supports three inference sources:

### 1. Webcam

To run real-time detection using the default webcam:

```bash
python src/inference.py
```

The default webcam source is `0`.

Press `q` to stop the webcam stream and close the display window.

### 2. Image

To run detection on a JPG image:

```python
from src.inference import run_inference

run_inference(
    source="path/to/image.jpg",
    weights_path="weights/best.pt"
)
```

The detection results are displayed with bounding boxes and class labels.

### 3. Video

To run detection on a video file:

```python
from src.inference import run_inference

run_inference(
    source="path/to/video.mp4",
    weights_path="weights/best.pt"
)
```

The video is processed frame by frame, and the annotated frames are displayed in a window.

By default, inference results are displayed without saving output files.

## Test Results

The following metrics were obtained during evaluation on the held-out test dataset (182 images):

| Metric | Score |
|---|---:|
| Precision | 0.994 |
| Recall | 0.998 |
| mAP@50 | 0.995 |
| mAP@50-95 | 0.859 |

These results represent one evaluation run on the project's test split. Actual performance may vary depending on image conditions, camera quality, lighting, hand orientation, and the input environment.

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLO framework.
- [SuperSura](https://huggingface.co/SuperSura/hand-gesture-yolo26n) for the pretrained YOLO26n checkpoint.
- [Hugging Face](https://huggingface.co/) for pretrained model hosting.
- [Roboflow](https://roboflow.com/) for dataset annotation and management.
