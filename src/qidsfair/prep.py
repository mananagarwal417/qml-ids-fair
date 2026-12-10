"""Leakage-free preparation.

Order of operations (every step is recorded in the returned `report`):
  1. numeric coercion, +/-inf -> NaN, drop NaN rows
  2. exact-duplicate removal on the raw feature vector (earliest occurrence kept) and removal of
     'conflicting' vectors (identical features, different label) -> no identical vector can ever
     appear on both sides of a split
  3. chronological block split inside every capture group, with a purge gap between blocks
  4. transformer (symmetric-log, clipping quantiles, min-max, one-hot) FITTED ON TRAIN ONLY
  5. mutual-information feature selection FITTED ON TRAIN ONLY
Nothing about validation/test data is used before step 4 except their ordering in time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- 1-2. cleaning
def clean_and_dedup(df: pd.DataFrame, feat_cols: list[str], cat_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    rep = {"rows_in": int(len(df))}
    num_cols = [c for c in feat_cols if c not in cat_cols]
    df = df.copy()
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=num_cols + ["timestamp", "label"])
    rep["dropped_nan_or_inf"] = int(before - len(df))

    df = df.sort_values(["timestamp"], kind="mergesort").reset_index(drop=True)
    h = pd.util.hash_pandas_object(df[feat_cols], index=False).to_numpy()
    df["_h"] = h
    nunique = df.groupby("_h")["label"].transform("nunique")
    conflict = (nunique > 1).to_numpy()
    rep["conflicting_vectors_dropped"] = int(conflict.sum())
    df = df[~conflict]
    dup = df["_h"].duplicated(keep="first").to_numpy()
    rep["exact_duplicates_dropped"] = int(dup.sum())
    df = df[~dup].drop(columns="_h").reset_index(drop=True)
    rep["rows_out"] = int(len(df))
    rep["attack_fraction"] = float(df["label"].mean())
    return df, rep


# --------------------------------------------------------------------------- 3. splitting
def chronological_split(df: pd.DataFrame, mode: str = "per_group_chronological",
                        fractions=(0.6, 0.2, 0.2), purge_frac: float = 0.01) -> pd.DataFrame:
    """Return df with a 'split' column in {train, val, test, purged}.

    per_group_chronological: inside each capture group the earliest 60% of flows are train, the next
        20% val, the last 20% test; `purge_frac` of the group is dropped at the end of train and val
        so that long connections cannot straddle a boundary.
    global_chronological: same, on the whole timeline (a harder, 'leave the later days out' test).
    """
    assert abs(sum(fractions) - 1.0) < 1e-9
    df = df.copy()
    df["split"] = "purged"
    groups = [("all", df.index)] if mode == "global_chronological" else \
        [(g, idx) for g, idx in df.groupby("group").groups.items()]
    for _, idx in groups:
        sub = df.loc[idx].sort_values("timestamp", kind="mergesort")
        n = len(sub)
        b1, b2 = int(fractions[0] * n), int((fractions[0] + fractions[1]) * n)
        p = max(1, int(purge_frac * n)) if n >= 100 else 0
        order = sub.index.to_numpy()
        df.loc[order[: max(b1 - p, 0)], "split"] = "train"
        df.loc[order[b1: max(b2 - p, b1)], "split"] = "val"
        df.loc[order[b2:], "split"] = "test"
    return df


def check_no_leakage(df: pd.DataFrame, feat_cols: list[str]) -> dict:
    """Hard assertions used by the pipeline AND by the unit tests."""
    h = pd.util.hash_pandas_object(df[feat_cols], index=False)
    sets = {s: set(h[df["split"] == s].to_numpy()) for s in ["train", "val", "test"]}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    assert all(v == 0 for v in overlap.values()), f"feature-vector overlap between splits: {overlap}"
    for g, sub in df[df["split"].isin(["train", "val", "test"])].groupby("group") \
            if df["group"].nunique() > 1 else [("all", df[df["split"].isin(["train", "val", "test"])])]:
        tmax = sub.loc[sub["split"] == "train", "timestamp"].max()
        vmin = sub.loc[sub["split"] == "val", "timestamp"].min()
        vmax = sub.loc[sub["split"] == "val", "timestamp"].max()
        smin = sub.loc[sub["split"] == "test", "timestamp"].min()
        if not np.isnan(tmax) and not np.isnan(vmin):
            assert tmax < vmin, f"train/val not chronological in group {g}"
        if not np.isnan(vmax) and not np.isnan(smin):
            assert vmax < smin, f"val/test not chronological in group {g}"
    return {"feature_vector_overlap": overlap, "chronology_ok": True}


# --------------------------------------------------------------------------- 4. transform
class FlowTransformer:
    """symlog -> clip at train quantiles -> min-max to [0,1]; categorical -> top-K one-hot.

    fit() sees TRAIN rows only. transform() clips unseen values into the train range, so
    validation/test values outside [0,1] are saturated (documented limitation)."""

    def __init__(self, num_cols, cat_cols=(), q_low=0.001, q_high=0.999, top_k=8):
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)
        self.q_low, self.q_high, self.top_k = q_low, q_high, top_k

    @staticmethod
    def _symlog(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, df: pd.DataFrame) -> "FlowTransformer":
        Z = self._symlog(df[self.num_cols].to_numpy(dtype=float))
        self.lo_ = np.quantile(Z, self.q_low, axis=0)
        self.hi_ = np.quantile(Z, self.q_high, axis=0)
        span = self.hi_ - self.lo_
        self.keep_ = span > 1e-12                      # zero-variance (on train) columns dropped
        self.cats_ = {c: list(df[c].value_counts().index[: self.top_k]) for c in self.cat_cols}
        self.names_ = [c for c, k in zip(self.num_cols, self.keep_) if k] + \
                      [f"{c}={v}" for c in self.cat_cols for v in self.cats_[c]] + \
                      [f"{c}=other" for c in self.cat_cols]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        Z = self._symlog(df[self.num_cols].to_numpy(dtype=float))
        Z = (np.clip(Z, self.lo_, self.hi_) - self.lo_) / np.where(self.hi_ - self.lo_ > 1e-12, self.hi_ - self.lo_, 1.0)
        parts = [Z[:, self.keep_]]
        for c in self.cat_cols:
            cats = self.cats_[c]
            vals = df[c].to_numpy()
            parts.append(np.stack([(vals == v).astype(float) for v in cats], axis=1))
            parts.append((~np.isin(vals, cats)).astype(float)[:, None])
        return np.hstack(parts)


def select_features(X: np.ndarray, y: np.ndarray, names: list[str], k: int, seed: int = 0,
                    sample: int = 50000, max_abs_corr: float = 0.95) -> tuple[list[int], dict]:
    """Mutual-information ranking on (a stratified sample of) the TRAIN rows only, with a redundancy filter:
    walking down the MI ranking, a feature is skipped if |Pearson r| >= max_abs_corr with a feature already
    chosen. Without this, near-copies (e.g. 'TotLen Fwd Pkts' and 'Subflow Fwd Byts') fill the k qubits."""
    if len(X) > sample:
        X, _, y, _ = train_test_split(X, y, train_size=sample, stratify=y, random_state=seed)
    mi = mutual_info_classif(X, y, random_state=seed)
    corr = np.nan_to_num(np.corrcoef(X, rowvar=False), nan=0.0)
    chosen, skipped = [], {}
    for i in np.argsort(-mi):
        i = int(i)
        twin = next((j for j in chosen if abs(corr[i, j]) >= max_abs_corr), None)
        if twin is not None:
            skipped[names[i]] = f"|r|={abs(corr[i, twin]):.3f} with {names[twin]}"
            continue
        chosen.append(i)
        if len(chosen) == k:
            break
    sel = sorted(chosen)
    return sel, {"selected": [names[i] for i in sel], "max_abs_corr": max_abs_corr, "skipped_as_redundant": skipped,
                 "mi": {names[i]: float(mi[i]) for i in np.argsort(-mi)[: max(k, 15)]}}


# --------------------------------------------------------------------------- sampling
def stratified_subsample(y: np.ndarray, n: int, seed: int, balanced: bool = False, min_per_class: int = 20):
    """Indices of a seed-controlled subsample. balanced=True gives equal class counts (for the VQC)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    if len(y) <= n and not balanced:
        return rng.permutation(idx)
    if balanced:
        pos, neg = idx[y == 1], idx[y == 0]
        m = min(n // 2, len(pos), len(neg))
        sel = np.concatenate([rng.choice(pos, m, replace=False), rng.choice(neg, m, replace=False)])
        return rng.permutation(sel)
    n_pos = max(min_per_class, int(round(n * y.mean())))
    n_pos = min(n_pos, int((y == 1).sum()), n - min_per_class)
    pos, neg = idx[y == 1], idx[y == 0]
    sel = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, min(n - n_pos, len(neg)), replace=False)])
    return rng.permutation(sel)
