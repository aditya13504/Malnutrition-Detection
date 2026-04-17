# Malnutrition Detection — Image-based Screening Toolkit

A compact, research-oriented pipeline for detecting malnutrition from face/portrait images using deep learning. The project combines a ResNet-50 backbone enhanced with CBAM attention and handcrafted feature extractors (Gabor, LBP) to form a multimodal feature fusion, trained with multi-task heads for severity classification, confidence estimation and explainability.

Key highlights
- ResNet-50 backbone with CBAM attention modules for improved feature focus.
- Multimodal feature extraction: Gabor filter bank + LBP features fused with CNN features.
- Multi-task heads: severity classification (malnutrition vs healthy), confidence estimation, and explainability score.
- Comprehensive preprocessing (Albumentations), dataset splitting utilities, training loop with AMP, checkpointing and evaluation tooling.

Repository layout (top-level)
- `demo.py` — Interactive demo and webcam inference tool.
- `requirements.txt` — Python dependency list for the project.
- `configs/training_config.yaml` — Default training configuration and hyperparameters.
- `data/` — Raw, aligned, processed datasets and splits.
- `models/` — Saved checkpoints and utilities for model persistence.
- `logs/` — TensorBoard logs generated during training.
- `results/` — Evaluation outputs, attention maps and plots.
- `src/` — Source code: preprocessing, models, training, evaluation.

Quick start

1. Create a Python environment and install dependencies (Windows example):

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Prepare your dataset under `data/raw/` organized by class directories (e.g., `Malnutrition/`, `Nutrition/`). Use the built-in splitter to create `data/processed`:

```python
from src.preprocessing.preprocessing import DatasetSplitter

splitter = DatasetSplitter(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
splitter.split_dataset('data/raw/malnutrition_kaggle', 'data/processed', copy=True)
```

3. (Optional) Inspect or adapt the default training configuration: `configs/training_config.yaml`.

Running the demo (inference)
- The interactive demo is `demo.py`. It supports analyzing image files or real-time webcam mode (requires OpenCV).

Run:

```bash
python demo.py
```

Follow the on-screen menu to select a file or start webcam mode. The demo expects a checkpoint at `models/checkpoints/best_model.pth` by default.

Training (programmatic example)

There is a `Trainer` class in `src/training/training.py` that orchestrates training/validation. Typical programmatic usage:

```python
import yaml
from src.models.models import ModelManager, MultiTaskLoss
from src.training.training import Trainer
from torch.optim import AdamW

config = yaml.safe_load(open('configs/training_config.yaml'))

manager = ModelManager()
model = manager.create_model(num_classes=config['model']['num_classes'], pretrained=config['model']['pretrained'], use_multimodal=config['model']['use_multimodal'])

# build your PyTorch Dataset / DataLoader instances: `train_loader`, `val_loader`

criterion = MultiTaskLoss(alpha=config['training']['loss']['focal_alpha'], gamma=config['training']['loss']['focal_gamma'], loss_weights=config['training']['loss']['task_weights'])
optimizer = AdamW(model.parameters(), lr=config['training']['optimizer']['lr'], weight_decay=config['training']['optimizer']['weight_decay'])

# scheduler example (ReduceLROnPlateau used in config)
from torch.optim.lr_scheduler import ReduceLROnPlateau
scheduler = ReduceLROnPlateau(optimizer, mode=config['training']['scheduler']['mode'], factor=config['training']['scheduler']['factor'], patience=config['training']['scheduler']['patience'], min_lr=config['training']['scheduler']['min_lr'])

trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, scheduler, config)
trainer.train(num_epochs=config['training']['num_epochs'])
```

Notes about training
- Mixed precision is enabled by default (`mixed_precision: true` in the config) — the `Trainer` uses `torch.cuda.amp` when available.
- Checkpointing and logging are configured in `configs/training_config.yaml` (`models/checkpoints`, `logs/training`).
- Early stopping and LR scheduler settings are provided in the same config file.

Model architecture (summary)
- Backbone: `ResNet50WithCBAM` — a ResNet-50 backbone adapted with CBAM (`ChannelAttention`, `SpatialAttention`).
- Feature extractors: `GaborFilterBank` and `LBPFeatureExtractor` produce handcrafted texture features.
- Multimodal fusion: `MultiModalFeatureExtractor` concatenates RGB features + Gabor + LBP then projects to a fusion embedding.
- Heads: `MultiTaskHeads` includes `SeverityClassificationHead` (classification logits), `ConfidenceEstimationHead` (scalar 0–1), and `ExplainabilityHead` (attention scalar).
- Loss: `MultiTaskLoss` combines a focal loss for classification (`FocalLoss`) with MSE losses for confidence and explainability.

Implementation notes and defaults
- Input image size: 224x224 (see `DataAugmentor` / `EnhancedDataAugmentor`).
- Normalization: ImageNet mean/std: [0.485, 0.456, 0.406] / [0.229, 0.224, 0.225].
- Augmentations: Albumentations pipeline with flips, rotation, brightness/contrast, noise, blur, compression and geometric distortions for robust training.
- Default batch size, optimizer, LR and training hyperparameters are in `configs/training_config.yaml`.

Evaluation and plotting
- `src/evaluation/evaluation.py` is an interactive runner for full evaluation (metrics, Grad-CAM visualizations, benchmarking).
- `src/evaluation/plot_training.py` extracts TensorBoard scalars and saves training metric plots to `results/plots/`.

Checkpoints, logs and results
- Checkpoints are saved under `models/checkpoints` (configurable).
- TensorBoard logs are written to `logs/training`. Use `tensorboard --logdir logs/training` to inspect.
- Evaluation outputs (metrics JSON, plots, attention maps) are written to `results/evaluation/` and `results/plots/`.

Development, tests and formatting
- Tests: `pytest` is included in `requirements.txt`. Run `pytest` from the project root.
- Formatting & linting: `black`, `flake8`, `isort`, `mypy` are listed in `requirements.txt` and used by maintainers.

Troubleshooting
- If webcam mode fails, ensure OpenCV is installed (`pip install opencv-python`).
- For GPU training, install a matching `torch` wheel for your CUDA version (see https://pytorch.org).
- If TensorBoard tags are missing, ensure training actually wrote scalars (check `logs/training`).

Contributing
- Open an issue for bugs or feature requests.
- Create small, focused pull requests. Please run linters and tests before submitting.

Acknowledgements
- This codebase is organized as a compact research pipeline combining modern CNN attention (CBAM) and handcrafted texture filters to improve robustness on small or noisy portrait datasets.

Contact
- For questions about the code, open an issue or contact the repository owner.
