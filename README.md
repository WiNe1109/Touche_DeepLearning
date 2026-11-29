# Touché 2024 Task 2 — Ideology & Power (Deep Learning from scratch)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# NVIDIA GPU: install the CUDA build of torch from https://pytorch.org/get-started/locally/
jupyter notebook touche_ideology_power.ipynb
```

## Folder structure
```
touche-dl/
├── touche_ideology_power.ipynb
├── requirements.txt
├── data/
│   ├── train/     <- trainingset-ideology-power.zip (Zenodo 10450641), extracted or just the .zip
│   ├── test/      <- ideology-power-st-testset.zip (Zenodo 11061650), extracted or just the .zip (optional)
│   └── glove/
│       └── glove.6B.100d.txt   <- from glove.6B.zip (https://nlp.stanford.edu/projects/glove/)
└── outputs/       <- created automatically (results.csv, models, predictions, plots)
```
Subfolders inside `train/` and `test/` don't matter: files are found recursively by name,
e.g. `orientation-gb-train.tsv`, `power-at-train.tsv`.
