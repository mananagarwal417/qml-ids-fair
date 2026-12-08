# qml-ids-fair

**Does quantum machine learning help network intrusion detection? A leakage-free, noise-aware evaluation on CIC-IDS2018 and UNSW-NB15.**
Course project S7CSPE06 (Quantum Computing), ABL 2, project **P04**, Siddaganga Institute of Technology.

A quantum-kernel SVM (QSVM) and a variational quantum classifier (VQC) are compared with tuned classical models
(gradient boosting, random forest, MLP, RBF-SVM, logistic regression) under **identical, leakage-free splits**, an
**equal tuning budget**, and **Qiskit Aer noise models**. A negative result ("quantum is not better") is an
acceptable and honestly reported outcome. No "quantum advantage" claim is made or possible at 8 qubits on a simulator.

## Reproduce everything (one command per dataset)
```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# put the raw files where configs/default.yaml says (see DATA_SOURCES.md), then:
make reproduce DATASET=unsw
make reproduce DATASET=cic
```
`make reproduce` = `smoke` -> `test` -> `data` (checksums) -> `prepare` -> `baseline` -> `experiments` -> `noise` -> `figures`.
Every figure and table is regenerated from `results/*.csv` by `scripts/06_stats_and_figures.py`.
Quick code check without the datasets (synthetic data, **numbers are not results**): `make smoke-synthetic`.

| step | script | output |
|---|---|---|
| environment + Bell smoke test | `scripts/00_smoke_test.py` | `results/env/environment.json` |
| raw-file checksums | `scripts/01_check_data.py` | `data/CHECKSUMS.sha256` |
| clean, de-duplicate, split, transform, select features | `scripts/02_prepare_data.py` | `data/processed/*`, `prep_report.json`, `figures/fig0_*` |
| baseline reproduction (analytic kernel, Qiskit-ML kernel, ad-hoc QSVC) | `scripts/03_baseline_reproduction.py` | `results/baseline/baseline_log.json` |
| main experiment, 20 seeds | `scripts/04_run_experiments.py` | `results/<ds>_<mode>/metrics_per_seed.csv`, `per_attack.csv`, `scores/` |
| shot + gate noise | `scripts/05_noise_study.py` | `noise_shots.csv`, `noise_gates.csv`, `noise_models_used.json` |
| tables, tests, figures | `scripts/06_stats_and_figures.py` | `report_tables.md`, `tables/*.csv`, `figures/*.png` |

## Design in six lines
1. **No leakage.** Exact duplicate and label-conflicting flow vectors removed *before* splitting; time-ordered 60/20/20 blocks inside every
   capture day with a purge gap; identifiers (IPs, ports, timestamps) never used as features; transforms and mutual-information feature
   selection fitted on **train rows only**; thresholds chosen on **validation** and frozen for test (`prep.py`, `metrics.py`, tests).
2. **Same inputs for every model.** 8 features (= 8 qubits), the same 2,000 training rows, the same 2,000 validation rows, one fixed test set.
3. **Equal tuning budget.** Optuna TPE, 30 trials, objective = validation PR-AUC, for all classical models and the QSVM.
   The VQC is far more expensive: 6 trials, tuned once and frozen (disclosed limitation); a *parity* variant gives every model the same 500 class-balanced rows.
4. **Cost of sub-sampling is visible.** Classical models are also run on up to 100,000 rows (`full`) and HGB on all features (`full_allfeat`).
5. **Noise.** Shot noise (exact binomial simulation, validated), and gate noise on real Qiskit-ML kernels in Aer density-matrix mode at *small scale*
   (n_train=150): depolarising 0.1/0.5/1 %, thermal relaxation, and a model built from FakeSherbrooke median calibration. See `noise_models_used.json`.
6. **Statistics.** 20 seeds; mean with 95 % bootstrap CI; paired Wilcoxon with Holm correction; Cliff's delta; a gain smaller than its interval is not claimed.

## Tests
`pytest -q tests` checks: no feature-vector overlap between splits, chronological order, train-only transforms, Aer Gram = analytic kernel (error < 1e-10),
Aer Gram = Qiskit-ML `FidelityQuantumKernel`, unbiased shot-noise simulation, metric values, Holm correction.

## Limits (read before quoting any number)
8-qubit noiseless/noisy **simulation**; sub-sampled training sets; one split protocol is primary; a result under an assumed noise model is a statement about that
model, not about hardware; the VQC is tuned with a smaller budget; attack families may appear only in later blocks (see `per_attack.csv`, `seen_in_train`).

## AI-tool use
See `AI_USE.md`. Licence: MIT. Cite the datasets (CIC-IDS2018: Sharafaldin et al. 2018; UNSW-NB15: Moustafa & Slay 2015) and respect their licences.
