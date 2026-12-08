# Reading Politics from Speech: Identifying Ideology and Power in Parliamentary Debates

Deep learning models built from scratch in PyTorch for **Touché 2024 Task 2 (CLEF 2024)**: predicting political **orientation** (`0`: left, `1`: right) and **power position** (`0`: opposition, `1`: coalition) from English translations (`text_en`) of parliamentary speeches across four European parliaments (`at`, `dk`, `gb`, `nl`).

**Team (Universitas Gadjah Mada):**
* Yusuf Imantaka Bastari (`24/532731/PA/22530`)
* Aditya Evan Rahmadani (`24/536755/PA/22771`)
* Khrisna Dwi Haryanto (`24/546482/PA/23198`)

---

## Repository Structure

```text
Touche_DeepLearning/
├── reading_politics_from_speech.ipynb   # Full executed notebook (EDA -> ablations -> RQ answers)
├── requirements.txt                     # Python dependencies
├── .gitignore
├── outputs/                             # Verified 3-seed metrics and figures
│   ├── results.csv
│   ├── per_parliament.csv
│   ├── eda_overview.png
│   ├── baseline_results.png
│   ├── per_parliament_errors.png
│   ├── length_quartiles.png
│   └── ablation_results.png
├── report/                              # IEEE two-column conference report
│   ├── report.tex
│   └── report.pdf
└── data/                                # Local datasets (not tracked by git)
    ├── train/                           # Touché 2024 TSVs (Zenodo 10450641)
    └── glove/
        └── glove.6B.100d.txt            # GloVe 6B 100d word vectors
```

---

## Setup and Reproduction

### 1. Create Environment and Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# Install CUDA PyTorch matching your GPU (https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Download Required Data
1. **Touché 2024 training data** (Zenodo `10450641`, CC BY 4.0): extract the `orientation/` and `power/` TSV files (`at`, `dk`, `gb`, `nl`) into `data/train/`.
2. **GloVe 6B 100d**: place `glove.6B.100d.txt` in `data/glove/glove.6B.100d.txt`.

### 3. Run the Notebook
```bash
jupyter notebook reading_politics_from_speech.ipynb
```
Completed runs are saved incrementally to `outputs/results.csv` and `outputs/per_parliament.csv` and skipped automatically if re-run.

### 4. Compile the IEEE Report
```bash
cd report
pdflatex report.tex
pdflatex report.tex
```

---

## Summary of Results (Test Macro-F1 %, Mean ± Std over 3 Seeds)

Evaluated on a leakage-free **80/10/10 speaker-grouped split** (verified zero speaker overlap) with train-only vocabularies on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`PyTorch 2.6.0+cu124`).

| Model / Variant | Orientation Macro-F1 (%) | Power Macro-F1 (%) | Avg GPU Time (s/epoch) |
| :--- | :---: | :---: | :---: |
| **B0** — TF-IDF (1–2-gram) + Logistic Regression | **69.18** | **73.14** | — |
| **M1** — Text CNN (widths 3, 4, 5) | 62.47 ± 1.20 | 68.23 ± 0.14 | 4.1–4.3 |
| **M2** — BiLSTM (final hidden states) | 58.79 ± 0.48 | 64.53 ± 1.05 | 21.5–30.5 |
| **M3** — BiLSTM + Additive Attention (512w, random) | 65.10 ± 1.27 | 69.77 ± 0.38 | 33.8–38.1 |
| **M4** — Hierarchical Attention Network (32×32w) | 65.50 ± 1.09 | 69.82 ± 0.49 | 16.8–17.7 |
| **M3 + GloVe 100d** (ablation, 512w) | **66.50 ± 0.49** | **70.04 ± 0.19** | 33.2–33.7 |
| **M3 (256 words)** (ablation, random) | 63.82 ± 0.65 | 66.93 ± 1.01 | 16.1–17.0 |
| **M3 (128 words)** (ablation, random) | 62.31 ± 0.29 | 65.02 ± 0.22 | 6.0–6.7 |

### Key Findings
* **RQ1 (Best model vs. TF-IDF):** Classical `B0` leads overall (`69.18%` / `73.14%`); `M3 + GloVe 100d` leads all scratch neural models (`66.50%` / `70.04%`).
* **RQ2 (Attention):** Additive attention (`M2 → M3`) delivers the largest neural jump (`+6.31 pp` orientation; `+5.24 pp` power) while surfacing interpretable political keywords.
* **RQ3 (Sentence hierarchy):** `M4` (HAN) trains ~2× faster than `M3` and outperforms `M3` on long speeches (`+2.55 pp` in the longest quartile of `power` speeches).
* **RQ4 (GloVe 100d):** Improves `M3` macro-F1 (`+1.40 pp` orientation; `+0.27 pp` power) and cuts 3-seed standard deviation in half on both tasks.
* **RQ5 (Power vs. ideology):** Power position is consistently easier to predict than ideology across every model (`+3.54` to `+5.76 pp`).
