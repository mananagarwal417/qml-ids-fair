"""Models and tuning. All models get the SAME Optuna budget, SAME objective (validation PR-AUC),
SAME seed-controlled sampler, and are fitted on TRAIN rows only (validation is for tuning, test is
touched once per model, after tuning is finished)."""
from __future__ import annotations

import logging
import warnings

import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from . import kernels as K

optuna.logging.set_verbosity(optuna.logging.WARNING)
log = logging.getLogger("qidsfair.models")

CLASSICAL = ["hgb", "rf", "mlp", "rbf_svm", "logreg"]


# ------------------------------------------------------------------ classical
def _suggest(name: str, t: optuna.Trial) -> dict:
    if name == "hgb":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.3, log=True),
                    max_depth=t.suggest_int("max_depth", 2, 10),
                    max_iter=t.suggest_int("max_iter", 50, 300),
                    l2_regularization=t.suggest_float("l2_regularization", 1e-4, 10.0, log=True))
    if name == "rf":
        return dict(n_estimators=t.suggest_int("n_estimators", 100, 300),
                    max_depth=t.suggest_int("max_depth", 3, 20),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10))
    if name == "mlp":
        return dict(hidden=t.suggest_categorical("hidden", ["32", "64", "64-32", "128-64"]),
                    alpha=t.suggest_float("alpha", 1e-6, 1e-1, log=True),
                    lr=t.suggest_float("lr", 1e-4, 1e-2, log=True))
    if name == "rbf_svm":
        return dict(C=t.suggest_float("C", 1e-2, 1e3, log=True),
                    gamma=t.suggest_float("gamma", 1e-3, 1e2, log=True))
    if name == "logreg":
        return dict(C=t.suggest_float("C", 1e-3, 1e3, log=True))
    raise ValueError(name)


def _make(name: str, p: dict, seed: int):
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=seed, class_weight="balanced", **p)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, class_weight="balanced_subsample", **p)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=tuple(int(h) for h in p["hidden"].split("-")), alpha=p["alpha"],
                             learning_rate_init=p["lr"], max_iter=300, early_stopping=True, random_state=seed)
    if name == "rbf_svm":
        return SVC(kernel="rbf", class_weight="balanced", random_state=seed, **p)
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed, **p)
    raise ValueError(name)


def _fit(name, model, X, y):
    if name == "mlp":                                     # MLP has no class_weight: use sample weights
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


def score(model, X) -> np.ndarray:
    """Continuous attack score (higher = more attack-like)."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def tune_classical(name: str, Xtr, ytr, Xva, yva, seed: int, n_trials: int):
    """Returns (fitted model, best_params, val_pr_auc)."""
    def objective(trial):
        p = _suggest(name, trial)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _fit(name, _make(name, p, seed), Xtr, ytr)
        return average_precision_score(yva, score(m, Xva))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(name, _make(name, best, seed), Xtr, ytr)
    return model, best, float(study.best_value)


# ------------------------------------------------------------------ quantum kernel SVM
class QSVMResult(dict):
    pass


def tune_qsvm(Xtr, ytr, Xva, yva, Xte, cfg_q: dict, seed: int, n_trials: int, test_state_cache: dict | None = None):
    """Quantum-kernel SVM with exact (statevector) kernels.

    The bandwidth is a categorical choice from cfg_q['bandwidth_grid'] (angle = bandwidth * pi * x, x in
    [0,1]), C is log-uniform. Gram matrices are cached per bandwidth, so n_trials costs 1 simulation
    pass per bandwidth, not per trial. Test states are cached across seeds (the test set is fixed)."""
    n_q = Xtr.shape[1]
    fm = K.build_feature_map(cfg_q["feature_map"], n_q, cfg_q.get("reps", 2), cfg_q.get("entanglement", "linear"))
    grid = list(cfg_q["bandwidth_grid"])
    G_tr, G_va, S_tr, diag = {}, {}, {}, {}
    for g in grid:
        S_tr[g] = K.statevectors(fm, g * np.pi * Xtr, seed=seed)
        S_va = K.statevectors(fm, g * np.pi * Xva, seed=seed)
        G_tr[g] = K.gram(S_tr[g])
        G_va[g] = K.gram(S_va, S_tr[g])
        diag[g] = K.kernel_diagnostics(G_tr[g], ytr)

    def objective(trial):
        g = trial.suggest_categorical("bandwidth", grid)
        C = trial.suggest_float("C", 1e-2, 1e3, log=True)
        m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(G_tr[g], ytr)
        return average_precision_score(yva, m.decision_function(G_va[g]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    g, C = study.best_params["bandwidth"], study.best_params["C"]
    model = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(G_tr[g], ytr)
    s_va = model.decision_function(G_va[g])

    cache = test_state_cache if test_state_cache is not None else {}
    key = (g, Xte.shape[0], float(Xte[:5].sum()))
    if key not in cache:
        cache[key] = K.statevectors(fm, g * np.pi * Xte, seed=seed)
    G_te = K.gram(cache[key], S_tr[g])
    s_te = model.decision_function(G_te)
    n = len(Xtr)
    res = QSVMResult(model=model, best_params={"bandwidth": g, "C": C}, val_pr_auc=float(study.best_value),
                     s_val=s_va, s_test=s_te, diag=diag, fm=fm, S_train=S_tr[g], G_train=G_tr[g],
                     kernel_pairs=int(n * (n - 1) // 2 + len(Xte) * n))
    return res


# ------------------------------------------------------------------ VQC (Qiskit-ML)
def build_vqc(n_qubits: int, fm_name: str, fm_reps: int, ansatz_reps: int, maxiter: int, shots: int,
              seed: int, noise_model=None):
    from qiskit.circuit.library import real_amplitudes, z_feature_map, zz_feature_map
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_machine_learning.algorithms import VQC

    fm = zz_feature_map(n_qubits, reps=fm_reps, entanglement="linear") if fm_name == "zz" else z_feature_map(n_qubits, reps=fm_reps)
    ans = real_amplitudes(n_qubits, reps=ansatz_reps, entanglement="linear")
    opts = {"backend_options": {"method": "statevector"}}
    if noise_model is not None:
        opts = {"backend_options": {"method": "density_matrix", "noise_model": noise_model}}
    sampler = AerSamplerV2(default_shots=shots, seed=seed, options=opts)
    init = np.random.default_rng(seed).uniform(-np.pi, np.pi, ans.num_parameters)
    return VQC(sampler=sampler, feature_map=fm, ansatz=ans, optimizer=COBYLA(maxiter=maxiter), initial_point=init)


def vqc_scores(vqc, angles: np.ndarray, noise_model=None, shots: int = 1024, seed: int = 0, weights=None) -> np.ndarray:
    """P(class 1) for each row. With noise_model, the SAME trained weights are evaluated under that noise.
    `weights` lets you evaluate saved weights on an untrained VQC object (used by the noise study)."""
    if noise_model is None and weights is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vqc.predict_proba(angles)[:, 1]
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    from qiskit_machine_learning.neural_networks import SamplerQNN
    nn = vqc.neural_network
    bo = {"method": "statevector"} if noise_model is None else {"method": "density_matrix", "noise_model": noise_model}
    sampler = AerSamplerV2(default_shots=shots, seed=seed, options={"backend_options": bo})
    qnn = SamplerQNN(circuit=nn.circuit, input_params=nn.input_params, weight_params=nn.weight_params,
                     interpret=vqc.interpret, output_shape=2, sampler=sampler)
    w = vqc.weights if weights is None else weights
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(qnn.forward(angles, w))[:, 1]


def tune_vqc(Xtr, ytr, Xva, yva, cfg_v: dict, seed: int, n_trials: int):
    """Small Optuna search (expensive: each trial trains a VQC). Uses a reduced training subset."""
    n_q = Xtr.shape[1]
    ntune = min(cfg_v["n_tune"], len(Xtr))

    def objective(trial):
        p = dict(fm_name=trial.suggest_categorical("fm_name", ["z", "zz"]),
                 ansatz_reps=trial.suggest_int("ansatz_reps", 1, 3),
                 scale=trial.suggest_categorical("scale", [0.5, 1.0]))
        vqc = build_vqc(n_q, p["fm_name"], 1, p["ansatz_reps"], cfg_v["tune_maxiter"], cfg_v["shots"], seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vqc.fit(p["scale"] * np.pi * Xtr[:ntune], ytr[:ntune])
        return average_precision_score(yva, vqc_scores(vqc, p["scale"] * np.pi * Xva))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def fit_vqc(Xtr, ytr, params: dict, cfg_v: dict, seed: int):
    vqc = build_vqc(Xtr.shape[1], params["fm_name"], 1, params["ansatz_reps"], cfg_v["maxiter"], cfg_v["shots"], seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vqc.fit(params["scale"] * np.pi * Xtr, ytr)
    return vqc
