# Fabric Defect Vision & SCADA Simulator

Inline industrial optical inspection system combining a fine-tuned PyTorch ResNet18 defect classifier, a simulated PLC conveyor state machine, and a 6-window Web SCADA HMI.

## Demo

https://github.com/user-attachments/assets/6428fa34-be7e-44b9-a2b0-d5f2134ee448

## Architecture

The project models an automated textile inspection station (`LINE-01`) with strict separation between computer vision inference, PLC control logic, and operator visualization:

- **Vision Pipeline (`ai/`):** Fine-tunes a pretrained ResNet18 backbone on 5 surface classes (`good`, `hole`, `objects`, `oil spot`, `thread error`) and runs low-latency single-frame inference with CUDA warm-up.
- **PLC Controller (`scada/plc.py`):** Deterministic finite state machine (`STOPPED`, `RUNNING`, `FAULT`, `E-STOP`) managing digital inputs (`I0.0`–`I0.5`), output coils (`Q0.0`–`Q0.3`), holding registers (`MW0`–`MW10`), batch counters, rejector actuation, and a 3-consecutive-reject safety interlock (`INT-301`).
- **6-Window Web SCADA HMI (`scada/server.py`, `scada/dashboard.html`):** Built on Python's standard `ThreadingHTTPServer` and vanilla HTML/CSS/JS with zero external web or GUI framework dependencies.

### SCADA HMI Windows

| Window | Function |
| :--- | :--- |
| **1. Main Window** | Master line control (`START`, `STOP`, `RESET FAULT`, `E-STOP`), live KPIs, full conveyor mimic, and station status summaries |
| **2. Process 1: Vision & Conveyor** | Belt drive speed control (`0.2–1.5 m/s`), live `CAM-01` capture frame, ResNet18 class probability bars, and per-frame inference latency |
| **3. Process 2: Sorting & Rejector** | Pneumatic diverter valve mimic (`Q0.2`), pass/reject bin levels (`I0.5` full sensor), confidence threshold & defect feed controls, interlock streak meter, and rejected items log |
| **4. Statistics** | Live SVG yield-rate trend chart, defect distribution breakdown, full inspection log with CSV export, and embedded offline model validation plots |
| **5. PLC Simulation** | Live state machine monitor, simulated digital inputs (`I0.0–I0.5`), output coils (`Q0.0–Q0.3`), memory registers (`MW0–MW10`), and manual fault injection |
| **6. Alarms & Diagnostics** | Severity-filtered PLC alarm/event log (`CRITICAL`, `WARN`, `INFO`) and system/AI telemetry (device, average latency, dataset index, uptime) |

## Project Structure

```text
bangle-ai-scada/
├── ai/
│   ├── train.py          # ResNet18 training pipeline, stratified split, metric plots
│   └── inference.py      # Thread-safe model wrapper and CLI inference utility
├── scada/
│   ├── plc.py            # Conveyor PLC state machine, coils, interlocks, alarm log
│   ├── server.py         # Multi-threaded HTTP server, JSON/CSV API, background feeder
│   └── dashboard.html    # 6-window operator HMI frontend
├── results/              # Training curves, confusion matrix, classification report
├── data/                 # Local dataset directory (gitignored)
├── models/               # Saved .pth checkpoints (gitignored)
└── requirements.txt
```

## Setup

Requires Python 3.12 (CUDA-enabled PyTorch recommended for training and low-latency inference).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
```

Organize the dataset inside `data/` with one subdirectory per class:

```text
data/
├── good/
├── hole/
├── objects/
├── oil spot/
└── thread error/
```

## Usage

**1. Train the classifier** (saves best weights to `models/defect_resnet18.pth` and evaluation artifacts to `results/`):

```bash
python ai/train.py
```

**2. Run single-image CLI inference:**

```bash
python ai/inference.py data/hole/<sample_image>.jpg
```

**3. Launch the 6-window SCADA HMI:**

```bash
python -m scada.server
```

The dashboard opens automatically at `http://127.0.0.1:8080`. Optional flags: `--host`, `--port`, and `--no-browser`.

## Local HTTP API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/state` | Real-time PLC state, I/O signals, counters, latest prediction, history, and alarms |
| `GET` | `/api/eval` | Offline validation metrics (`metrics.json`) and classification report text |
| `GET` | `/api/export` | Downloads the current batch inspection history as `inspection_log.csv` |
| `POST` | `/api/control` | Executes operator/simulation actions (`start`, `stop`, `estop`, `reset_fault`, `step`, `inject_defect`, `trip_fault`, `empty_bins`, `reset_counters`) |
| `POST` | `/api/settings` | Updates `belt_speed_mps`, `confidence_threshold`, or `defect_rate` at runtime |

## Model Performance

Trained for 8 epochs using AdamW (`lr=1e-3`), cosine annealing, and FP16 mixed precision on an 80/20 stratified split (25,600 total samples):

- **Validation accuracy:** 96.78%
- **Training time:** 217.1 s (NVIDIA RTX 3070 Ti Laptop GPU)
- **Inference latency:** ~4.2 ms/frame (CUDA)

| Training Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Curves](results/training_curves.png) | ![Confusion Matrix](results/confusion_matrix.png) |

Detailed per-class precision, recall, and F1 scores are available in `results/classification_report.txt`.