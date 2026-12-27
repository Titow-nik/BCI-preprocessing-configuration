# Preprocessing Configuration and Method Choice in Motor-Imagery BCI

Companion code and data for the manuscript:

> **"Preprocessing configuration and method choice are complementary
> determinants of motor-imagery BCI accuracy: a systematic comparison
> on 109 subjects"**
> (submitted to Journal of Neuroscience Methods)

## Overview

This repository contains the full analysis pipeline and results for a
systematic comparison of **6 decoding pipelines** across **4 preprocessing
configurations** on the open **EEGBCI dataset** (109 subjects, 64-channel EEG).
Unlike typical benchmarks that fix the preprocessing configuration, we treat
the configuration (frequency band + epoch window) as an independent factor
and evaluate its contribution within each decoding method.

### Key findings

- Tangent-space pipelines achieve the highest accuracy
  (TS+LDA: 69.0% on the population-optimal configuration), outperforming
  classical pipelines by 2.5–4.2 percentage points (Wilcoxon signed-rank, p ≤ 0.008).
- The configuration effect is significant within 5 of 6 pipelines
  (Friedman test; e.g., +3.3 pp for TS+LDA, p = 0.0070), comparable in
  magnitude to the method effect.
- The population-optimal configuration (cfg2) is optimal for only 34.9% of subjects.
- 39.4% of subjects remain at chance level even under their subject-optimal
  configuration.

## Repository structure
├── run_analysis.py # full experiment: 109 subjects x 4 configs x 6 pipelines
├── make_tables.py # reproduces ALL tables and statistics of the paper
├── requirements.txt # pinned dependencies
├── README.md
├── LICENSE
└── data/
└── methods_comparison_full.csv # 2616 rows = 109 x 4 x 6 (main results)


## Data

### `data/methods_comparison_full.csv`

One row per (subject, configuration, method):

| Column    | Description                                          |
|-----------|------------------------------------------------------|
| `subject` | Subject ID (1–109)                                   |
| `config`  | Preprocessing configuration (`cfg1`–`cfg4`)          |
| `method`  | Decoding pipeline (`bp_lda`, `csp_lda`, `csp_svm`, `mdm`, `ts_lda`, `ts_svm`) |
| `acc`     | Mean 5-fold CV accuracy (fraction, 0–1)              |
| `std`     | SD of accuracy across the 5 CV folds                 |
| `n_epochs`| Number of epochs used for this subject/configuration |

### Raw EEG data

Raw data are **not** stored here. They are downloaded automatically by
MNE-Python on the first run of `run_analysis.py` from PhysioNet
(EEG Motor Movement/Imagery Dataset, Schalk et al., 2004) and cached
locally in `~/mne_data`.

## Preprocessing configurations

| ID   | Frequency band (Hz) | Epoch window (s, relative to cue) | Description                     |
|------|---------------------|-----------------------------------|---------------------------------|
| cfg1 | 7–30                | 1–5                               | broadband sensorimotor, late window |
| cfg2 | 7–30                | 0–4                               | broadband sensorimotor, early window |
| cfg3 | 8–13                | 1–5                               | mu band                         |
| cfg4 | 13–30               | 1–5                               | beta band                       |

## Decoding pipelines

| Pipeline  | Features                              | Classifier                        |
|-----------|---------------------------------------|-----------------------------------|
| `bp_lda`  | log-variance per channel (64)         | shrinkage LDA (`shrinkage='auto'`) |
| `csp_lda` | CSP, 8 components, log-variance       | shrinkage LDA                     |
| `csp_svm` | CSP, 8 components, log-variance       | z-scoring + linear SVM (C=1)      |
| `mdm`     | covariance matrices (OAS estimator)   | MDM (Riemannian mean distance)    |
| `ts_lda`  | covariances (OAS) → tangent space     | shrinkage LDA                     |
| `ts_svm`  | covariances (OAS) → tangent space     | z-scoring + linear SVM (C=1)      |

## Installation

Requires Python 3.10+ (developed and tested on Python 3.14).

```bash
git clone <https://github.com/Titow-nik/BCI-preprocessing-configuration>
cd <BCI-preprocessing-configuration>
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
1. Run the full experiment
python run_analysis.py
Results are appended to data/results_all.csv after each subject.
Resume support: already computed (subject, method) pairs are skipped,
so an interrupted run continues from where it stopped.
Run a subset of pipelines: python run_analysis.py --methods ts_lda mdm
Start from scratch: python run_analysis.py --clean

2. Reproduce all paper statistics
python make_tables.py
Prints: overall means, configuration × method matrix, Table 2 (method
comparison on cfg2 with Wilcoxon p-values), Table 3 (Friedman configuration
effect per method), and subject-specificity statistics (Section 3.1),
including the chance-level share.
Statistical procedures
Subject accuracy = mean over 5 stratified CV folds (random_state=42);
group statistics = mean ± SD over 109 subjects.
Method comparisons: Wilcoxon signed-rank test, paired across subjects,
computed on cfg2.
Configuration effect: Friedman test over the 4 configurations within
each method.
Chance-level threshold per subject: 0.5 + 1.64 * sqrt(0.25 / N),
where N = number of epochs (one-sided binomial approximation, α = 0.05).
Significance level α = 0.05 throughout.
Reproducibility notes
All randomness is fixed (random_state=42); pipelines are deterministic.
Full grid runtime: ~8700 s (single CPU thread batch, no GPU required).
Versions of all dependencies are pinned in requirements.txt.

## Citation
If you use this code or data, please cite the paper:
@article{titow2026configuration,
  title={Preprocessing configuration and method choice are complementary
         determinants of motor-imagery BCI accuracy: a systematic
         comparison on 109 subjects},
  author={Titow, Nikita},
  journal={Journal of Neuroscience Methods},
  year={2026},
  note={under review}
}

## Ethics
Secondary analysis of fully anonymized, publicly released human EEG data.
The original data collection was approved by the institutional review board
(Schalk et al., 2004); no additional ethical approval was required.

## License
MIT

## Contact
Nikita Titow - titow.nik.stud@gmail.com
