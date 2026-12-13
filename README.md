# Orthogonal foldover designs for Data Banzhaf values

Code for the CS480 course project "Data Valuation as a Designed Experiment: Orthogonal Foldover Designs for Banzhaf Values" (Zhihao Liu, University of Waterloo, Fall 2026).

Data Banzhaf values are usually estimated by training a model on random subsets of the data (MSR). We pick the subsets from a randomized Hadamard design and add the complement of each subset (foldover). The estimator is the same difference of means as MSR, so it costs the same number of trainings. The code compares it with MSR, paired sampling and Kernel Banzhaf, and with GELS and OFA for weighted Banzhaf values.

## Setup

Tested with Python 3.11 on macOS (Apple M2 Pro).

```
pip install -r requirements.txt
```

Data:
- Digits and the synthetic task come with scikit-learn.
- Fashion-MNIST is downloaded into `data/` the first time it is used.
- `data/adult.data` is the UCI Adult training file (Becker and Kohavi, 1996).

## Files

| File | What it does |
|---|---|
| `core.py` | data sets, utilities, the designs (MSR, Hadamard, foldover, Rao-Hamming) and the estimators |
| `baselines.py` | our re-implementation of GELS and OFA, following [watml/fastpvalue](https://github.com/watml/fastpvalue) and [watml/one-for-all](https://github.com/watml/one-for-all); on the same subsets it gives the same values as the authors' code up to rounding error |
| `mlp.py` | MLP utility; trains many small networks in parallel on the GPU (CUDA or Apple MPS, else CPU) |
| `knn.py` | KNN utility and the closed form for its exact Banzhaf values |
| `run_main.py` | main experiment (logistic regression and MLP utilities) |
| `run_weighted.py` | weighted Banzhaf values |
| `run_knn.py` | KNN utility with exact values, with and without added noise |
| `spectrum.py` | Fourier-energy decomposition and the predicted MSEs |
| `check_*.py` | small checks: exactness, KNN closed form against brute force, least squares for weighted values |
| `tables.py`, `figures.py` | tables and figures of the report from `results/` |
| `run_all.sh` | reruns everything |

## Reproducing the report

All results used in the report are already in `results/`, so the tables and figures can be rebuilt in a few seconds:

```
python tables.py     # Tables 2-4, ablation, KNN and data-cleaning numbers
python figures.py    # figures/dv_mse.pdf, spectrum.pdf, knn.pdf, noise.pdf
```

To rerun the experiments, use `./run_all.sh`, or run one setting:

```
python run_main.py digits 1000 lr        # DATASET N UTILITY [R], UTILITY in lr, sgd, det, noisy
python run_weighted.py adult 500 lr 0.8  # DATASET N UTILITY W [R]
python run_knn.py
```

| In the report | Command |
|---|---|
| Table 2, Figure 1, data cleaning | `run_main.py` with `lr` and `sgd`, then `tables.py` / `figures.py` |
| Table 3 | `run_main.py` with `det` and `noisy` (n = 1000) |
| Figure 2 | `spectrum.py lr` and `spectrum.py mlp` |
| Exactness paragraph | `check_exact.py` |
| Figures 3 and 4 | `run_knn.py` |
| Table 4 | `run_weighted.py` |
| Least-squares check for weighted values | `check_ols_weighted.py` |

The first run of each setting computes reference values from 131,072 trainings and caches them in `results/`. This step takes most of the time. The whole suite takes several hours on a laptop.

## Notes

- Every run uses a fixed seed, so `lr`, `det` and KNN reproduce the saved numbers exactly. `sgd` draws a fresh seed for every training on purpose, so its numbers change slightly from run to run. `noisy` gives every MLP training a different initialization, but drawn from a fixed seed, so a rerun on the same device gives the same numbers.
- MLP results can differ slightly between devices (CPU, CUDA, MPS).
- In the code, `msr_pair` is paired sampling, `kb` is Kernel Banzhaf and `design` is the Hadamard design without foldover.
