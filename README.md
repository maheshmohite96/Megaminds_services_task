# EdgeSegFormer Project (Starter)

This repository contains a starter implementation for an edge-aware semantic segmentation project (UNetEdge starter), prepared for the Developer Round 1 task.

## Quick start
1. Create virtualenv and install dependencies:
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. Place a small test dataset under `data/sample_images/` with matching `images/` and `masks/` or update paths in `src/train.py`.

3. Run a smoke training run (1 epoch):
```bash
python -m src.train --data_root data/sample_images --batch 2 --epochs 1
```

The repository includes:
- src/dataset.py
- src/model.py
- src/losses.py
- src/train.py
- src/utils.py
- submission/Developer_Round_1.pdf (your uploaded instructions)


## SegFormer Integration
Added `src/backbones/segformer.py` (MiT-like fallback) and `src/model_segformer.py` (EdgeSegFormer model).
Paper and case study drafts added to submission/.
Instruction file path: /mnt/data/Developer_Round_1.pdf



