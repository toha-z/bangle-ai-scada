


# Fabric Defect Vision & SCADA Simulator

Inline optical defect inspection system combining a fine-tuned ResNet18 classifier with a simulated PLC conveyor controller and a browser-based SCADA HMI.

## Overview

The system simulates an automated textile inspection station (`LINE-01`):

- **Vision pipeline (`ai/`):** Fine-tunes a pretrained ResNet18 model on 5 surface classes (`good`, `hole`, `objects`, `oil spot`, `thread error`) and runs real-time single-frame inference on GPU/CPU.
- **PLC logic (`scada/plc.py`):** Tracks conveyor state (`STOPPED`, `RUNNING`, `FAULT`, `E-STOP`), digital output coils (`Q0.0`–`Q0.3`), batch counters, rejector actuation, and a consecutive-defect line interlock (trips to `FAULT` after 3 consecutive rejects).
- **Web SCADA HMI (`scada/server.py`, `scada/dashboard.html`):** Built on Python's standard HTTP server with live polling, animated conveyor mimic, operator controls, alarm/event log, defect injection for testing interlocks, and CSV log export.

![SCADA HMI](results/scada_hmi.png)

https://github.com/user-attachments/assets/1552a3d1-cfce-48ad-b080-9d34342bb3f8
## Project Structure

```text
bangle-ai-scada/
├── ai/
│   ├── train.py          # ResNet18 training, stratified split, metric export
│   └── inference.py      # Model wrapper and CLI inference utility
├── scada/
│   ├── plc.py            # Conveyor PLC state machine, coils, alarm log
│   ├── server.py         # Multi-threaded HTTP server and inspection loop
│   └── dashboard.html    # Operator HMI frontend
├── results/              # Training curves, confusion matrix, classification report
├── data/                 # Local dataset directory (gitignored)
├── models/               # Saved .pth checkpoints (gitignored)
└── requirements.txt
```

## Setup

Requires Python 3.12 (with CUDA-enabled PyTorch recommended for training and low-latency inference).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
```

Place the dataset folders inside `data/` so each class has its own subdirectory:

```text
data/
├── good/
├── hole/
├── objects/
├── oil spot/
└── thread error/
```

## Usage

**1. Train the classifier:**

```bash
python ai/train.py
```

Saves the best checkpoint to `models/defect_resnet18.pth` and writes plots and evaluation metrics to `results/`.

**2. Test inference on a single image:**

```bash
python ai/inference.py data/hole/<sample_image>.jpg
```

**3. Launch the SCADA HMI:**

```bash
python -m scada.server
```

The dashboard opens automatically at `http://127.0.0.1:8080`. Use `--port` to change the port or `--no-browser` to run headless.

## Model Performance

Trained for 8 epochs using AdamW (`lr=1e-3`), cosine annealing, and FP16 mixed precision on an 80/20 stratified split (25,600 total samples):

- **Validation accuracy:** 96.78%
- **Training time:** 217.1 s (RTX 3070 Ti Laptop GPU)
- **Inference latency:** ~4.2 ms/frame (CUDA)

| Training Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Curves](results/training_curves.png) | ![Confusion Matrix](results/confusion_matrix.png) |

Detailed per-class precision, recall, and F1 scores are available in `results/classification_report.txt`.
