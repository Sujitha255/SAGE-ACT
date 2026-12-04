# SAGE-ACT
## Synthetic Action Generation & Enhancement for Action Classification Training

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C?logo=pytorch&logoColor=white)
![Stable Diffusion](https://img.shields.io/badge/Generative%20AI-Stable%20Diffusion%20v1.5-8A2BE2)
![MobileNetV2](https://img.shields.io/badge/Classifier-MobileNetV2-4A90D9)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-97%20Passed-brightgreen)

> **Final-Year B.Tech / Major Project | Information Technology**

SAGE-ACT is an end-to-end AI/ML system that uses Generative AI (**Stable Diffusion v1.5**) to synthesise human action frames, filters low-quality outputs through automated quality checks, trains an action recognition model (**MobileNetV2**), and evaluates whether synthetic data boosts recognition performance when combined with limited real-world data.

### 📄 Documentation & Deliverables
- 📘 **[Project Report (PDF)](SAGE-ACT_Project_Report.pdf)** | [DOCX](SAGE-ACT_Project_Report.docx)
- 📊 **[Presentation Slides (PDF)](SAGE-ACT_Presentation.pdf)** | [PPTX](SAGE-ACT_Presentation.pptx)
- 📓 **[Colab GPU Generation Notebook](notebooks/generation_demo.ipynb)**

---

## System Architecture

```mermaid
flowchart LR
    A["Stable Diffusion v1.5<br/>(Colab T4 GPU / Local)"] --> B["Synthetic Frames"]
    R["Real Action Videos (.mp4)"] --> R2["Leakage-Free Frame Extractor"]
    B --> C["Quality Filtering<br/>(Laplacian Blur + dHash + CLIP)"]
    C -->|Pass| D["Clean Training Dataset"]
    C -->|Reject| X["Rejected Folder"]
    R2 --> D
    D --> E["MobileNetV2 Trainer<br/>(Exp A, B, C)"]
    E --> F["Evaluation<br/>(Accuracy, F1, Confusion Matrix)"]
    E --> G["Live Image & Video Prediction"]
```

---

## Research Question

> *"Can Generative AI-generated synthetic human action frames improve human action recognition performance when combined with limited real-world training data?"*

---

## Action Classes

| # | Class   |
|---|---------|
| 1 | Walking |
| 2 | Running |
| 3 | Jumping |
| 4 | Waving  |
| 5 | Sitting |

---

## Quick Start

### 1. Prerequisites

- **Python 3.10** (confirmed: 3.10.9)
- Windows 10/11 or Linux/macOS
- 8 GB+ RAM recommended (14 GB available on dev machine)
- NVIDIA GPU with CUDA optional but recommended for image generation

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install PyTorch (CPU — matches this machine)

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
```

> ⚠️ **Important:** The machine currently has `torch 2.14.1` with a mismatched `torchvision 0.22.1` installed in user site-packages. This causes a `RuntimeError: operator torchvision::nms does not exist` error. Using a virtual environment avoids this conflict.

### 4. Install All Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

---

## Project Structure

```
SAGE-ACT/
├── app.py                  # Streamlit entry point
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .gitignore
│
├── config/
│   └── settings.py         # Centralised configuration (paths, constants)
│
├── modules/                # Backend AI/ML logic
│   ├── generator.py        # Synthetic image generation (Phase 3)
│   ├── dataset_manager.py  # Dataset I/O and metadata (Phase 4)
│   ├── preprocessing.py    # Image preprocessing (Phase 4)
│   ├── quality_checker.py  # Blur, duplicate, CLIP checks (Phase 5)
│   ├── classifier.py       # MobileNetV2 model definition (Phase 7)
│   ├── training.py         # Training loop (Phase 7)
│   ├── video_processor.py  # Frame extraction & video assembly (Phase 8-9)
│   └── evaluation.py       # Metrics & experiment comparison (Phase 10)
│
├── ui/                     # Streamlit page modules
│   ├── dashboard.py
│   ├── generation_page.py
│   ├── dataset_page.py
│   ├── quality_page.py
│   ├── video_page.py
│   ├── prediction_page.py
│   ├── training_page.py
│   └── evaluation_page.py
│
├── data/
│   ├── synthetic/{class}/  # Generated images per class
│   ├── real/{class}/       # Real dataset images per class
│   ├── processed/          # Preprocessed/accepted images
│   ├── rejected/           # Filtered-out images
│   └── metadata/           # CSV/JSON metadata files
│
├── models/
│   └── checkpoints/        # Saved model weights (.pth files)
│
├── outputs/
│   ├── videos/             # Assembled synthetic video clips
│   └── results/            # Experiment result JSON files
│
├── notebooks/
│   └── generation_demo.ipynb  # Colab-compatible generation notebook
│
└── tests/
    └── test_phase1_structure.py
```

---

## Technology Stack

| Component | Library / Tool |
|---|---|
| Web App | Streamlit |
| Deep Learning | PyTorch + TorchVision |
| Image Generation | Hugging Face Diffusers (Stable Diffusion) |
| Model Hub | Hugging Face Transformers |
| Video/Image Processing | OpenCV, Pillow |
| Data Science | NumPy, Pandas, Scikit-learn |
| Visualisation | Matplotlib |
| Optional Quality Scoring | CLIP via sentence-transformers |

---

## GPU Notes

- Image generation with Stable Diffusion is **very slow on CPU** (~5–15 min per image).
- For faster generation, use a machine with an NVIDIA GPU and install the CUDA version of PyTorch.
- A Google Colab notebook (`notebooks/generation_demo.ipynb`) is provided for GPU-accelerated generation without needing a local GPU.
- Model **training** runs on CPU but is feasible for small datasets; expect 5–20 min per experiment depending on dataset size and epoch count.

---

## Experiments

| Experiment | Training Data | Test Data |
|---|---|---|
| A | Real only | Real (held-out) |
| B | Synthetic only | Real (held-out) |
| C | Real + Synthetic | Real (held-out) |

---

## Screenshots

| Dashboard | Model Training | Evaluation Results |
|---|---|---|
| ![Dashboard](screenshots/dashboard.png) | ![Model Training](screenshots/Model%20training.png) | ![Evaluation](screenshots/Evaluation.png) |

---

## Development Phases

| Phase | Topic | Status |
|---|---|---|
| 1 | Environment & Project Structure | ✅ Done |
| 2 | Requirements, Config & README | ✅ Done |
| 3 | Synthetic Image Generation | ✅ Done |
| 4 | Dataset Management & Preprocessing | ✅ Done |
| 5 | Quality Checks (Blur, dHash, CLIP) | ✅ Done |
| 6 | Real Dataset Integration (Leakage-Free) | ✅ Done |
| 7 | Action Recognition Training (MobileNetV2) | ✅ Done |
| 8 | Video Frame Extraction & Prediction | ✅ Done |
| 9 | Synthetic Video Assembly | ✅ Done |
| 10 | Experiment Comparison & Evaluation | ✅ Done |
| 11 | Full 8-Page Streamlit Dashboard | ✅ Done |
| 12 | Integration & Testing (97/97 Passing) | ✅ Done |
| 13 | Bug Fixes & Dark UI Styling | ✅ Done |
| 14 | Documentation, Report & Presentation | ✅ Done |

