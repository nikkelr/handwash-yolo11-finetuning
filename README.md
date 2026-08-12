# Hand-Washing Step Detection — YOLO11n Fine-Tuning

A computer vision proof-of-concept for detecting **six hand-washing steps** using a fine-tuned **Ultralytics YOLO11n** object detection model.

The project demonstrates an end-to-end transfer-learning workflow: dataset retrieval, dataset validation, class-distribution inspection, GPU training, checkpointing, validation, and inference-ready model export.

## Project Highlights

- **Task:** Hand-washing step detection
- **Model:** YOLO11n (`yolo11n.pt`) pretrained weights
- **Training approach:** Transfer learning / fine-tuning
- **Framework:** Ultralytics YOLO
- **Dataset:** Roboflow Handwash Dataset, version 7
- **Classes:** 6 hand-washing steps
- **Training environment:** Google Colab Free
- **GPU:** NVIDIA Tesla T4
- **Image size:** 640 × 640
- **Epochs:** 60
- **Batch size:** 8
- **AMP:** Enabled
- **Optimizer:** AdamW selected automatically by Ultralytics
- **Seed:** 42
- **Checkpointing:** Google Drive

## Dataset

The Roboflow dataset contains:

| Split | Images |
|---|---:|
| Train | 1,472 |
| Validation | 164 |
| Test | 162 |

Classes:

1. `step_1`
2. `step_2`
3. `step_3`
4. `step_4`
5. `step_5`
6. `step_6`

The dataset export reports a **CC BY 4.0** license.

Source: https://universe.roboflow.com/handwash-x8aqn/handwash_dataset/dataset/7

## Model Architecture

YOLO11n was initialized from pretrained weights and adapted from the original 80-class detection head to the project's 6 target classes.

Training log:

- YOLO11n parameters: **2,591,010**
- Gradients: **2,590,994**
- Compute: **6.5 GFLOPs**
- Pretrained weights transferred: **448 / 499 items**

This is a practical example of fine-tuning a pretrained object detector rather than training a detection model from scratch.

## Training Configuration

```python
model.train(
    data="data.yaml",
    epochs=60,
    imgsz=640,
    batch=8,
    device=0,
    workers=2,
    amp=True,
    optimizer="auto",
    patience=15,
    seed=42,
    cache=False,
    save=True,
    save_period=10,
    plots=True,
    val=True,
)
```

### Why these settings?

- **YOLO11n:** Lightweight model suitable for experimentation and edge-oriented applications.
- **640px:** Standard detection resolution balancing accuracy and GPU memory.
- **Batch 8:** Safer setting for a free Colab T4 environment.
- **AMP:** Reduces GPU memory usage and accelerates training through mixed precision.
- **Early stopping:** Prevents unnecessary training when validation performance stops improving.
- **Google Drive checkpoints:** Protects model artifacts from Colab session termination.

## Validation Results

The best checkpoint was validated on the **164-image validation split**.

| Metric | Result |
|---|---:|
| Precision | **0.964** |
| Recall | **0.990** |
| mAP@50 | **0.995** |
| mAP@50-95 | **0.799** |

Per-class mAP@50-95:

| Class | mAP@50-95 |
|---|---:|
| step_1 | 0.776 |
| step_2 | 0.800 |
| step_3 | 0.772 |
| step_4 | 0.760 |
| step_5 | 0.844 |
| step_6 | 0.840 |

The validation run also reported:

- Preprocess: **0.4 ms/image**
- Inference: **5.0 ms/image**
- Postprocess: **6.7 ms/image**

> Note: These are validation results from the notebook. A separate test-set evaluation should be run before presenting the model as production-ready.

## Training Progress

The validation mAP@50-95 improved from:

- Epoch 1: **0.448**
- Epoch 20: **0.756**
- Epoch 40: **0.777**
- Epoch 60: **0.788**
- Best checkpoint validation: **0.799**

Training completed in approximately **0.557 hours** on a Tesla T4.

## Project Structure

```text
handwash-yolo11n/
├── handwash_yolo11n_colab_free.ipynb
├── README.md
└── artifacts/
    └── best.pt              # optional: model checkpoint
```

The notebook contains the complete training workflow.

## How to Run

### 1. Open the notebook

Open:

```text
handwash_yolo11n_colab_free.ipynb
```

in Google Colab.

### 2. Enable GPU

In Colab:

```text
Runtime → Change runtime type → GPU
```

The notebook was tested with a Tesla T4.

### 3. Add the Roboflow API key

Create a Roboflow API key and add it to Colab Secrets as:

```text
ROBOFLOW_API_KEY
```

The notebook downloads dataset version 7 using the Roboflow SDK.

### 4. Install dependencies

```bash
pip install -U ultralytics roboflow pyyaml
```

### 5. Train

Run the training cell to fine-tune YOLO11n.

The best checkpoint is saved as:

```text
handwash_run1/weights/best.pt
```

## Inference

After training, load the best checkpoint:

```python
from ultralytics import YOLO

model = YOLO("handwash_run1/weights/best.pt")

results = model.predict(
    source="path/to/image.jpg",
    imgsz=640,
    conf=0.25
)
```

For video:

```python
results = model.predict(
    source="path/to/video.mp4",
    imgsz=640,
    conf=0.25
)
```

## Application Architecture

The intended application separates **visual step detection** from the **compliance timer**:

```text
Camera / Video
      │
      ▼
YOLO11n Fine-Tuned Model
      │
      ▼
Detect Hand-Washing Step
(step_1 ... step_6)
      │
      ▼
Step Tracking / Sequence Logic
      │
      ▼
20-Second Compliance Timer
      │
      ▼
Compliance Result
```

The notebook focuses on the **YOLO-based visual detection component**. The 20-second compliance timer is a separate application-layer component.

## Engineering Considerations

### Data imbalance

The training annotations are not perfectly balanced across classes. For example, the training split contains fewer `step_1` annotations than several other classes. This should be considered when improving the model.

### Validation vs. test performance

The notebook reports detailed validation metrics, but the final README should not treat validation performance as equivalent to unseen test performance. A dedicated test evaluation is recommended before production deployment.

### Production improvements

Potential next steps:

- Evaluate the final model on the 162-image test split.
- Add a confusion matrix and per-class error analysis.
- Collect more diverse real-world images and videos.
- Improve class balance.
- Add temporal smoothing / sequence validation for video.
- Implement the 20-second compliance timer.
- Export to ONNX or another deployment format.
- Benchmark inference on the target deployment device.
- Add Docker/FastAPI serving for API-based inference.
- Add monitoring for model confidence and false detections.

## Resume / Portfolio Value

This project demonstrates practical experience in:

- Computer Vision
- Object Detection
- YOLO11
- Transfer Learning
- Fine-Tuning
- PyTorch-based model training
- Dataset preparation and validation
- Roboflow dataset integration
- GPU training with CUDA
- Automatic Mixed Precision (AMP)
- Model evaluation using Precision, Recall and mAP
- Google Colab GPU workflows
- Model checkpointing
- Computer Vision inference
- Designing ML components for an application workflow

### Example Resume Bullet

> Fine-tuned a pretrained YOLO11n object-detection model on a 1,798-image hand-washing dataset to detect six procedural steps; trained for 60 epochs on a Tesla T4 using AMP and achieved 96.4% precision, 99.0% recall, and 0.799 mAP@50-95 on the validation set.

## Reproducibility

Training configuration uses a fixed random seed of `42`. The notebook records the dataset version, model configuration, training parameters, validation metrics, and checkpoint paths to make the experiment reproducible.

## License

This repository contains the training notebook and project documentation. The Roboflow dataset is separately identified in its export as **CC BY 4.0**; review the dataset's license and attribution requirements before redistributing dataset files.

---

**Project:** Hand-Washing Step Detection  
**Model:** YOLO11n  
**Framework:** Ultralytics  
**Environment:** Google Colab + Tesla T4
