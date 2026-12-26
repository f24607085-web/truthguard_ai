#### `truthguard_ai/CHANGELOG.md`

# Changelog

## [1.0.0] - 2026-12-25
### Added
- Scoped project to two primary deep learning tasks (text misinformation classifier and visual manipulation CNN).
- Implemented formal, bounded Final Risk Score formula (`src/models/fusion_scorer.py`) with configurable modality weights, cross-modal agreement synergy, and single-modality fallback.
- Built permission-free data pipelines using built-in `scikit-learn` datasets (`fetch_20newsgroups` and `fetch_olivetti_faces`) with leakage-free subject-disjoint splitting.
- Added PyTorch training loop (`src/training/trainer.py`) with AdamW, cosine LR scheduling, early stopping, and gradient clipping.
- Added evaluation suite (`src/training/evaluator.py`), CLI prototype (`src/app/cli_demo.py`), and unit test suite (`tests/test_fusion_scorer.py`).

## [0.2.0] - 2026-12-10
### Changed
- Removed secondary tasks (audio deepfake detection, bot-network graph analysis, URL phishing).