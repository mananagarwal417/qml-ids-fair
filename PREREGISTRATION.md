# Pre-registration (freeze with `git tag prereg-v1` BEFORE running experiments on real data)

Date frozen: ____________  Commit: ____________

**Question.** On leakage-free time-ordered splits of CIC-IDS2018 and UNSW-NB15, with 8 features and equal tuning budgets,
does a quantum-kernel SVM or a VQC match or beat tuned classical models?

**Hypotheses (stated before results).**
- H1: QSVM PR-AUC is *not higher* than tuned gradient boosting (HGB) on either dataset (we expect no advantage).
- H2: QSVM is within the seed-level CI of the RBF-SVM on the same rows (a bandwidth-tuned fidelity kernel behaves like a classical kernel).
- H3: Under gate noise the kernel off-diagonal variance falls and PR-AUC degrades monotonically with the two-qubit error rate.
- H4: Part of any gap to full-data classical models is due to sub-sampling and feature reduction (variants `sub` vs `full` vs `full_allfeat`).

**Fixed before looking at validation/test results.** Datasets and files; split protocol `per_group_chronological` (60/20/20, purge 1 %);
robustness protocol `global_chronological`; k = 8 features chosen by mutual information on train; n_train 2000, n_val 2000, n_test 10000 (test_seed 12345);
20 seeds (0-19); Optuna TPE 30 trials, objective validation PR-AUC; ZZ feature map reps 2, linear entanglement, bandwidth grid in `configs/default.yaml`;
noise models in `configs/default.yaml`.

**Primary metric:** test PR-AUC (attack = positive). **Secondary:** macro-F1 at the validation-optimal threshold; false-alarm rate at the validation threshold that gives >= 95 % recall.
**Primary comparisons (Holm-corrected, family = 5 classical models):** QSVM vs each classical model, variant `sub`; VQC vs each, variant `parity`.
**Decision rule:** a difference is reported as a gain/loss only if the 95 % bootstrap CI of the mean paired difference excludes zero.
**Allowed deviations:** none after the tag. Anything changed later is listed under "Deviations" in the report with the reason.
Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv
Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv
Friday-16-02-2018_TrafficForML_CICFlowMeter.csv
Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv
Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv
Friday-02-03-2018_TrafficForML_CICFlowMeter.csv