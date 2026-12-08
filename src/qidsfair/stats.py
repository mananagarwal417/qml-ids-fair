"""Statistics used in the report. Seeds are the unit of replication (20 by default)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_ci(x, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi): percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def paired_comparison(df: pd.DataFrame, metric: str, model_a: str, models_b: list[str],
                      variant: str = "sub") -> pd.DataFrame:
    """Per-seed paired differences (a - b), Wilcoxon signed-rank, Holm across the models in models_b,
    bootstrap CI of the mean difference, and a flag whether the CI excludes zero."""
    d = df[df["variant"] == variant]
    wide = d.pivot_table(index="seed", columns="model", values=metric)
    rows, pv = [], []
    for b in models_b:
        if model_a not in wide or b not in wide:
            continue
        pair = wide[[model_a, b]].dropna()
        diff = (pair[model_a] - pair[b]).to_numpy()
        mean, lo, hi = bootstrap_ci(diff)
        try:
            p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        except ValueError:
            p = 1.0
        pv.append(p)
        rows.append({"a": model_a, "b": b, "metric": metric, "n_seeds": len(diff), "mean_diff": mean,
                     "ci_lo": lo, "ci_hi": hi, "median_diff": float(np.median(diff)),
                     "cliffs_delta": cliffs_delta(pair[model_a], pair[b]), "p_wilcoxon": p,
                     "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    if rows:
        for r, ph in zip(rows, holm(pv)):
            r["p_holm"] = ph
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, metrics: list[str], by=("variant", "model")) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(list(by)):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in metrics:
            mean, lo, hi = bootstrap_ci(g[m].to_numpy())
            row[m] = mean
            row[m + "_lo"], row[m + "_hi"] = lo, hi
        out.append(row)
    return pd.DataFrame(out)


def shots_to_fraction(shots: list[int], values: list[float], reference: float, frac: float = 0.95):
    """Smallest shot count whose mean metric reaches frac * reference (None if never)."""
    for s, v in sorted(zip(shots, values)):
        if v >= frac * reference:
            return s
    return None
