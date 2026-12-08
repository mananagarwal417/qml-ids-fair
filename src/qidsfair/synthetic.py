"""Synthetic IDS-like flow generator.

PURPOSE: unit tests and an end-to-end smoke run of the pipeline when the real datasets are not
present. Numbers produced from this generator are NEVER research results; they only show that
the code runs. Attack families switch on and off over time so chronological splits are non-trivial.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATTACKS = ["DoS", "Scan", "BruteForce", "Exfil"]


def make_synthetic(n_rows: int = 60000, n_features: int = 24, seed: int = 0, n_days: int = 4,
                   dup_fraction: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    per_day = n_rows // n_days
    frames = []
    base_t = 1_500_000_000
    mu = rng.normal(2.0, 1.0, n_features)
    sig = rng.uniform(0.6, 1.4, n_features)
    # each attack family shifts a different random subset of features
    shifts = {a: rng.normal(0, 1.2, n_features) * (rng.random(n_features) < 0.35) for a in ATTACKS}
    for d in range(n_days):
        t = np.sort(rng.uniform(0, 86400, per_day))
        phase = t / 86400.0
        cat = np.array(["Benign"] * per_day, dtype=object)
        fam = [ATTACKS[d % 4], ATTACKS[(d + 1) % 4]]      # two families active per day
        for j, f in enumerate(fam):
            lo, hi = (0.15, 0.45) if j == 0 else (0.55, 0.85)
            win = (phase >= lo) & (phase < hi)
            is_att = win & (rng.random(per_day) < 0.55)
            cat[is_att] = f
        Z = rng.normal(0, 1, (per_day, n_features))
        X = mu + sig * Z
        for a in ATTACKS:
            m = cat == a
            X[m] += shifts[a] * rng.uniform(0.6, 1.4, (m.sum(), 1))
        X = np.exp(X) - 1.0                                  # heavy tails like byte/packet counters
        X[:, :3] = np.round(X[:, :3])                        # integer-like counters
        X[:, 3] = -X[:, 3] * (rng.random(per_day) < 0.05)    # sentinel-like negatives
        df = pd.DataFrame(X, columns=[f"f{i:02d}" for i in range(n_features)])
        df["proto"] = rng.choice(["tcp", "udp", "icmp"], per_day, p=[0.7, 0.25, 0.05])
        df["timestamp"] = base_t + d * 86400 + t
        df["group"] = f"day{d}"
        df["attack_cat"] = cat
        df["label"] = (cat != "Benign").astype(int)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # inject exact duplicates (real flow logs contain them) to exercise de-duplication
    n_dup = int(dup_fraction * len(out))
    dup = out.sample(n_dup, random_state=seed).copy()
    dup["timestamp"] = dup["timestamp"] + rng.uniform(1, 600, n_dup)
    out = pd.concat([out, dup], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return out
