# TruthGuard AI: A Multimodal Misinformation and Deepfake Review Assistant

A modular, reproducible **Python + PyTorch** deep learning project developed for **Artificial Neural Networks and Deep Learning (CS380)** at the **National University of Technology (NUTECH)**.

TruthGuard AI focuses strictly on **two core detection modalities** and introduces a **transparent, mathematically calibrated Final Risk Score**:

1. **Text Misinformation & Credibility Classifier (`src/models/text_model.py`)** — Compact Residual MLP operating over TF-IDF + TruncatedSVD semantic vectors combined with explicit linguistic credibility cues.
2. **Visual Manipulation & Deepfake Artifact Detector (`src/models/image_model.py`)** — Compact 3-stage Convolutional Neural Network (CNN) analyzing 64×64 grayscale facial crops and spatial/frequency tampering artifacts.
3. **Explainable Multimodal Risk Fusion (`src/models/fusion_scorer.py`)** — Bounded weighted linear fusion with cross-modal agreement synergy and graceful single-modality fallback.

## Setup Instructions

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.train_all
python -m scripts.evaluate_all
python -m src.app.cli_demo --text "BREAKING!! Secret cure EXPOSED before authorities hide it!!!"
python -m unittest discover -s tests -v