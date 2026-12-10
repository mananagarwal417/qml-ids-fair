"""Clean -> de-duplicate -> chronological split -> train-only transform -> MI feature selection."""
import sys, pathlib, argparse, logging
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from qidsfair.utils import load_config, ensure_dir, dump_json
from qidsfair import data as D, prep as P

logging.basicConfig(level=logging.INFO, format="%(message)s")
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["unsw", "cic", "synthetic"])
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--split-mode", default=None)
a = ap.parse_args(); cfg = load_config(a.config)
mode = a.split_mode or cfg["split"]["mode"]
out = ensure_dir(f"data/processed/{a.dataset}_{mode}")

df = D.load_dataset(a.dataset, cfg)
cat_cols = D.categorical_columns(a.dataset, df)
feat = D.feature_columns(df)
df, rep = P.clean_and_dedup(df, feat, cat_cols)
df = P.chronological_split(df, mode, cfg["split"]["fractions"], cfg["split"]["purge_frac"])
rep["leakage_check"] = P.check_no_leakage(df, feat)
rep["split_counts"] = df["split"].value_counts().to_dict()
rep["attack_fraction_by_split"] = df[df.split != "purged"].groupby("split")["label"].mean().to_dict()

tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
tf = P.FlowTransformer([c for c in feat if c not in cat_cols], cat_cols).fit(tr)       # TRAIN ONLY
Xtr, Xva, Xte = tf.transform(tr), tf.transform(va), tf.transform(te)
ytr, yva, yte = (x["label"].to_numpy() for x in (tr, va, te))
k = cfg["features"]["n_features"]
sel, mi = P.select_features(Xtr, ytr, tf.names_, k, seed=0, sample=cfg["features"]["mi_sample"], max_abs_corr=cfg["features"].get("max_abs_corr", 0.95))  # TRAIN ONLY
rep["feature_selection"] = mi; rep["n_features_after_transform"] = len(tf.names_)

# fixed test subsample: natural prevalence, identical for every model and seed
n_test = cfg["sampling"]["n_test"]
if len(Xte) > n_test:
    idx = np.sort(np.random.default_rng(cfg["sampling"]["test_seed"]).choice(len(Xte), n_test, replace=False))
    Xte, yte, te = Xte[idx], yte[idx], te.iloc[idx]
rep["test_rows_used"] = int(len(Xte)); rep["train_attacks"] = sorted(set(tr["attack_cat"]) - {"Benign"})
np.savez_compressed(out / "arrays.npz", Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                    atr=tr["attack_cat"].to_numpy(), ava=va["attack_cat"].to_numpy(), ate=te["attack_cat"].to_numpy(),
                    sel=np.array(sel), names=np.array(tf.names_))
dump_json(rep, out / "prep_report.json")
print(pd.Series(rep).to_string()[:2500])

# FIRST PLOT (Activity 1 evidence): attack fraction over time and the split boundaries
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3))
d = df[df.split != "purged"].copy(); d["bin"] = pd.qcut(d["timestamp"].rank(method="first"), 60, labels=False)
for s, c in zip(["train", "val", "test"], ["tab:blue", "tab:orange", "tab:green"]):
    g = d[d.split == s].groupby("bin")["label"].mean(); ax.scatter(g.index, g.values, s=14, c=c, label=s)
ax.set_xlabel("time bin (chronological, all groups)"); ax.set_ylabel("attack fraction")
ax.set_title(f"{a.dataset}: attack prevalence by time bin and split ({mode})"); ax.legend()
ensure_dir("figures"); fig.tight_layout(); fig.savefig(f"figures/fig0_prevalence_{a.dataset}_{mode}.png", dpi=200)
print("wrote", out)
