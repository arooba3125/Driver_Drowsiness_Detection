# Live Driver Distraction and Drowsiness Monitor

This project detects driver distraction and drowsiness using computer vision, deep learning, NLP, explainable AI, and ensemble learning.

**Main features:**
- Driver distraction classification
- Eye open/closed detection
- Yawn detection
- Live webcam monitoring
- BERT-based incident report analysis
- Explainable AI using Grad-CAM and highlighted risk factors
- Multi-agent risk fusion system

---

## Prerequisites

Before running the project, make sure the following are installed and available.

### System requirements

| Requirement | Details |
|-------------|---------|
| **Operating system** | Windows 10/11 (recommended; alarm uses `winsound`) |
| **Python** | Python 3.9 – 3.11 |
| **Webcam** | Built-in or USB camera (required for live monitoring) |
| **RAM** | 8 GB minimum (16 GB recommended for TensorFlow + PyTorch) |
| **Disk space** | ~2 GB free (dependencies + model files) |
| **GPU** | Optional; CPU inference is supported |

### Software to install

1. **Python 3** — [https://www.python.org/downloads/](https://www.python.org/downloads/)  
   During installation on Windows, enable **“Add Python to PATH”**.

2. **Git** (optional) — only needed if cloning the repository.

3. **Webcam drivers** — ensure the camera works in the system camera app before running the monitor.

### Python packages

All core dependencies are listed in `requirements.txt`. For NLP model training, two extra packages are also required (see [Train the incident BERT model](#3-optional-train-the-incident-bert-model)).

### Required project files

The following must exist before running the live monitor:

```
models/improved_eye_state_model.h5
models/yawn_detection_model.h5
models/improved_eye_class_labels.json
models/yawn_class_labels.json
models/incident_bert_model/    (fine-tuned DistilBERT + tokenizer + label_map.json)
data/incidents.csv             (only needed for (re)training NLP model)
```

Pre-trained model files are included in the repository. If any `.h5` file is missing, train the vision models using `notebooks/01_dataset_inspection.ipynb` (requires image datasets under `datasets/`).

---

## Installation

Open a terminal in the project root folder (`Driver_Distraction_Drowsiness_Monitor`).

### 1. Create a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
py -m venv venv
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install extra packages for NLP training (optional)

Only needed if you plan to retrain the incident text classifier:

```bash
pip install datasets evaluate
```

---

## How to Run the Project

All commands below are run from the **project root** directory.  
Scripts in `src/` import each other locally, so set `PYTHONPATH` to `src` before running.

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "src"
```

**Windows (Command Prompt):**
```cmd
set PYTHONPATH=src
```

**Linux / macOS:**
```bash
export PYTHONPATH=src
```

---

### 1. Check webcam (recommended first step)

Verify that OpenCV can access your camera:

```bash
python src/test/check_camera.py
```

Expected output: a line such as `Camera working: backend=..., index=0`.

---

### 2. Run the main live combined monitor

This is the full system: eye detection, yawn detection, Grad-CAM XAI, NLP incident analysis, alarm, and logging.

```bash
python src/live_combined_monitor.py
```

**Controls while the monitor is running:**

| Key | Action |
|-----|--------|
| `i` | Enter incident text in the terminal for NLP risk analysis |
| `q` | Quit the monitor |

**Outputs created automatically:**
- `logs/monitor_log.csv` — periodic session metrics
- `evidence/` — JPEG snapshots on HIGH RISK (main frame + Grad-CAM overlays)

---

### 3. Run the eye-only monitor (optional)

Standalone eye open/closed and drowsiness detection without yawn or NLP fusion:

```bash
python src/live_eye_monitor.py
```

Press `q` to quit.

---

### 4. Test the NLP incident classifier (optional)

Run sample incident sentences through the fine-tuned DistilBERT model:

```bash
python src/test/test_incident_bert_cases.py
```

Or run a single demo from the incident module:

```bash
python src/incident_bert.py
```

---

### 5. (Optional) Train the incident BERT model

Retrain or fine-tune the text classifier on `data/incidents.csv`:

```bash
pip install datasets evaluate
python src/train_incident_bert.py
```

Training saves the updated model to `models/incident_bert_model/`.

**Training settings (default):**
- Base model: `distilbert-base-uncased`
- Train/validation split: 80% / 20% (stratified)
- Epochs: 4
- Best checkpoint selected by macro F1

---

### 6. (Optional) Train vision models

Eye-state and yawn CNN models are trained in the Jupyter notebook:

```bash
jupyter notebook notebooks/01_dataset_inspection.ipynb
```

Image datasets must be placed under `datasets/` (see notebook for expected folder layout). Trained models are saved to `models/`.

---

## Project Structure

```
Driver_Distraction_Drowsiness_Monitor/
├── data/
│   └── incidents.csv              # NLP training data
├── datasets/                      # Image datasets (not tracked in git)
├── models/                        # Trained model weights and label maps
├── src/
│   ├── live_combined_monitor.py   # Main live system (start here)
│   ├── live_eye_monitor.py        # Eye-only monitor
│   ├── train_incident_bert.py     # NLP training script
│   ├── incident_bert.py           # NLP inference + rule fusion
│   ├── xai_utils.py               # Grad-CAM utilities
│   ├── monitor_logger.py          # CSV logging + evidence capture
│   ├── alarm.py                   # Audible alert controller
│   └── test/                      # Camera and NLP test scripts
├── logs/                          # Runtime CSV logs
├── evidence/                      # HIGH RISK snapshot images
├── notebooks/                     # Dataset EDA and CNN training
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'alarm'` | Set `PYTHONPATH=src` and run from the project root |
| `No working camera found` | Close other apps using the webcam; run `check_camera.py`; try a different USB port |
| `FileNotFoundError` for `.h5` models | Ensure `models/` contains the pre-trained files listed above |
| Slow live FPS | Lower resolution is already set to 640×480; set `SHOW_XAI_WINDOWS = False` in `live_combined_monitor.py` |
| TensorFlow / PyTorch install errors | Use Python 3.10 or 3.11; install packages inside an active virtual environment |
| Alarm does not sound | Alarm uses Windows `winsound`; it is not supported on Linux/macOS without code changes |

---

## Quick Start (summary)

```powershell
# 1. Clone or open the project, then:
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Set module path and test camera
$env:PYTHONPATH = "src"
python src/test/check_camera.py

# 3. Run the full live monitor
python src/live_combined_monitor.py
```
