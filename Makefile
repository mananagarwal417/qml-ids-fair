# One-command reproduction:  make reproduce DATASET=unsw     (then DATASET=cic)
PY ?= python
DATASET ?= unsw
CFG ?= configs/default.yaml

.PHONY: env smoke test data prepare baseline experiments noise figures reproduce smoke-synthetic
env:        ; $(PY) -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
smoke:      ; $(PY) scripts/00_smoke_test.py
test:       ; $(PY) -m pytest -q tests
data:       ; $(PY) scripts/01_check_data.py --config $(CFG)
prepare:    ; $(PY) scripts/02_prepare_data.py --dataset $(DATASET) --config $(CFG)
baseline:   ; $(PY) scripts/03_baseline_reproduction.py
experiments:; $(PY) scripts/04_run_experiments.py --dataset $(DATASET) --config $(CFG)
noise:      ; $(PY) scripts/05_noise_study.py --dataset $(DATASET) --config $(CFG)
figures:    ; $(PY) scripts/06_stats_and_figures.py --dataset $(DATASET) --config $(CFG)
reproduce: smoke test data prepare baseline experiments noise figures
# code-only check on synthetic data (numbers are NOT results)
smoke-synthetic:
	$(PY) scripts/02_prepare_data.py --dataset synthetic --config configs/smoke.yaml
	$(PY) scripts/04_run_experiments.py --dataset synthetic --config configs/smoke.yaml
	$(PY) scripts/05_noise_study.py --dataset synthetic --config configs/smoke.yaml
	$(PY) scripts/06_stats_and_figures.py --dataset synthetic --config configs/smoke.yaml
