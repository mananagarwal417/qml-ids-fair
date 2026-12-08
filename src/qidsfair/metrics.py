"""Metrics. Thresholds are ALWAYS chosen on validation scores and then frozen for the test set."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def best_f1_threshold(y: np.ndarray, s: np.ndarray, n_candidates: int = 400) -> float:
    cand = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_candidates)))
    best, best_t = -1.0, float(cand[0])
    for t in cand:
        f = f1_score(y, (s >= t).astype(int), average="macro", zero_division=0)
        if f > best:
            best, best_t = f, float(t)
    return best_t


def threshold_for_recall(y: np.ndarray, s: np.ndarray, target: float = 0.95) -> float:
    """Largest score threshold whose recall (TPR) on `y` is >= target."""
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[0]]) if len(ok) else float(thr[-1])


def far(y: np.ndarray, pred: np.ndarray) -> float:
    neg = (y == 0)
    return float(((pred == 1) & neg).sum() / max(neg.sum(), 1))


def recall(y: np.ndarray, pred: np.ndarray) -> float:
    pos = (y == 1)
    return float(((pred == 1) & pos).sum() / max(pos.sum(), 1))


def evaluate(y_val, s_val, y_test, s_test, recall_target: float = 0.95) -> dict:
    t_f1 = best_f1_threshold(y_val, s_val)
    t_rec = threshold_for_recall(y_val, s_val, recall_target)
    pred_f1 = (s_test >= t_f1).astype(int)
    pred_rec = (s_test >= t_rec).astype(int)
    return {
        "f1_macro": float(f1_score(y_test, pred_f1, average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, s_test)),
        "roc_auc": float(roc_auc_score(y_test, s_test)) if len(np.unique(y_test)) > 1 else float("nan"),
        "far_at_valthr_recall95": far(y_test, pred_rec),       # false-alarm rate at the val-chosen 95%-recall threshold
        "recall_at_valthr_recall95": recall(y_test, pred_rec), # recall that threshold actually achieves on test
        "thr_f1": t_f1,
        "thr_recall95": t_rec,
    }


def per_attack_recall(attack_cat_test: np.ndarray, y_test: np.ndarray, s_test: np.ndarray, thr: float,
                      train_attacks: set[str]) -> pd.DataFrame:
    pred = (s_test >= thr).astype(int)
    rows = []
    for a in sorted(set(attack_cat_test) - {"Benign"}):
        m = attack_cat_test == a
        rows.append({"attack": a, "support": int(m.sum()), "recall": float(pred[m].mean()),
                     "seen_in_train": a in train_attacks})
    return pd.DataFrame(rows)
