"""Tables (CSV + markdown for the report) and every figure, regenerated from results/*.csv only."""
import sys, pathlib, argparse, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from qidsfair.utils import load_config, ensure_dir
from qidsfair import stats as ST

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--split-mode", default=None); a = ap.parse_args(); cfg = load_config(a.config)
mode = a.split_mode or cfg["split"]["mode"]; tag = f"{a.dataset}_{mode}"
res = ensure_dir(f"results/{tag}"); tab = ensure_dir(res / "tables"); fig_dir = ensure_dir("figures")
df = pd.read_csv(res / "metrics_per_seed.csv")
METRICS = ["pr_auc", "f1_macro", "far_at_valthr_recall95", "recall_at_valthr_recall95", "fit_time_s"]
summ = ST.summarise(df, METRICS); summ.to_csv(tab / "summary_all_variants.csv", index=False)

def fmt(r, m): return f"{r[m]:.3f} [{r[m+'_lo']:.3f}, {r[m+'_hi']:.3f}]"
md = [f"# Results tables: {tag}", "", "Mean over seeds with 95% bootstrap CI (10,000 resamples). n = number of seeds.", ""]
for variant in ["sub", "parity", "full", "full_allfeat"]:
    s = summ[summ.variant == variant]
    if s.empty: continue
    md += [f"## Variant `{variant}`", "", "| model | n | PR-AUC | macro-F1 | FAR@95% recall | recall@thr | fit time (s) |", "|---|---|---|---|---|---|---|"]
    for _, r in s.sort_values("pr_auc", ascending=False).iterrows():
        md.append(f"| {r.model} | {int(r.n_seeds)} | {fmt(r,'pr_auc')} | {fmt(r,'f1_macro')} | {fmt(r,'far_at_valthr_recall95')} | {r.recall_at_valthr_recall95:.3f} | {r.fit_time_s:.1f} |")
    md.append("")
# paired tests: quantum vs every classical model, per variant
allp = []
for variant, qm in [("sub", ["qsvm"]), ("parity", ["qsvm", "vqc"])]:
    for q in qm:
        for metric in ["pr_auc", "f1_macro"]:
            p = ST.paired_comparison(df, metric, q, [m for m in df.model.unique() if m != q], variant)
            if len(p): p.insert(0, "variant", variant); allp.append(p)
if allp:
    P = pd.concat(allp); P.to_csv(tab / "paired_tests.csv", index=False)
    md += ["## Paired tests (quantum minus classical, per seed; Holm-adjusted Wilcoxon)", "",
           "| variant | a | b | metric | mean diff [95% CI] | Cliff's d | p (Holm) | CI excludes 0 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in P.iterrows():
        md.append(f"| {r.variant} | {r.a} | {r.b} | {r.metric} | {r.mean_diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.cliffs_delta:+.2f} | {r.p_holm:.3f} | {r.ci_excludes_zero} |")
    md.append("")
# ---------------------------------------------------------------- Fig 1: PR-AUC by model
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, variant in zip(axes, ["sub", "parity"]):
    s = summ[summ.variant == variant].sort_values("pr_auc")
    if s.empty: continue
    err = np.vstack([s.pr_auc - s.pr_auc_lo, s.pr_auc_hi - s.pr_auc])
    ax.barh(s.model, s.pr_auc, xerr=err, color=["tab:red" if m in ("qsvm", "vqc") else "tab:gray" for m in s.model], capsize=3)
    ax.set_title(f"variant: {variant}"); ax.set_xlabel("test PR-AUC (mean, 95% bootstrap CI over seeds)")
fig.suptitle(f"{a.dataset} ({mode}); red = quantum"); fig.tight_layout(); fig.savefig(fig_dir / f"fig1_prauc_{tag}.png", dpi=200); plt.close(fig)
# ---------------------------------------------------------------- Fig 2: kernel concentration vs bandwidth
dg = res / "kernel_diagnostics.csv"
if dg.exists():
    d = pd.read_csv(dg).groupby("bandwidth")[["offdiag_var", "kta"]].agg(["mean", "std"])
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].errorbar(d.index, d[("offdiag_var", "mean")], d[("offdiag_var", "std")], marker="o"); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("bandwidth (angle = bw * pi * x)"); ax[0].set_ylabel("variance of off-diagonal kernel entries")
    ax[1].errorbar(d.index, d[("kta", "mean")], d[("kta", "std")], marker="o", color="tab:green"); ax[1].set_xscale("log")
    ax[1].set_xlabel("bandwidth"); ax[1].set_ylabel("kernel-target alignment")
    fig.suptitle(f"{a.dataset}: kernel concentration (train Gram, mean +/- sd over seeds)"); fig.tight_layout(); fig.savefig(fig_dir / f"fig2_concentration_{tag}.png", dpi=200); plt.close(fig)
# ---------------------------------------------------------------- Fig 3: shot noise
if (res / "noise_shots.csv").exists():
    n = pd.read_csv(res / "noise_shots.csv"); ref = n[n.shots == 0].pr_auc.mean(); g = n[n.shots > 0]
    rows = [(s, *ST.bootstrap_ci(x.pr_auc.to_numpy())) for s, x in g.groupby("shots")]
    sh, mu, lo, hi = zip(*rows); fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar(sh, mu, [np.array(mu) - lo, np.array(hi) - mu], marker="o", capsize=3); ax.axhline(ref, ls="--", c="k", label="exact kernel")
    ax.axhline(0.95 * ref, ls=":", c="gray", label="95% of exact"); ax.set_xscale("log"); ax.set_xlabel("shots per kernel entry"); ax.set_ylabel("test PR-AUC"); ax.legend()
    ax.set_title(f"{a.dataset}: QSVM under shot noise"); fig.tight_layout(); fig.savefig(fig_dir / f"fig3_shots_{tag}.png", dpi=200); plt.close(fig)
    need = ST.shots_to_fraction(list(sh), list(mu), ref)
    md += ["## Shot noise", "", f"Exact-kernel PR-AUC (noise seeds) = {ref:.3f}. Smallest shot count reaching 95% of it: **{need}**.", ""]
# ---------------------------------------------------------------- Fig 4: gate noise
if (res / "noise_gates.csv").exists():
    gdf = pd.read_csv(res / "noise_gates.csv"); gdf["label"] = gdf.model + "|" + gdf.noise
    s = gdf.groupby("label")["pr_auc"].agg(["mean", "std", "count"]).sort_values("mean"); s.to_csv(tab / "gate_noise_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(s) + 1.2)); ax.barh(s.index, s["mean"], xerr=s["std"].fillna(0), capsize=3, color="tab:purple")
    ax.set_xlabel("test PR-AUC (mean +/- sd over noise seeds; SMALL-SCALE study)"); fig.tight_layout(); fig.savefig(fig_dir / f"fig4_gates_{tag}.png", dpi=200); plt.close(fig)
    md += ["## Gate-noise study (small scale)", "", s.round(3).to_markdown(), ""]
# ---------------------------------------------------------------- Fig 5: per-attack recall
pa = res / "per_attack.csv"
if pa.exists():
    p = pd.read_csv(pa); p = p[p.variant == "sub"]
    if len(p):
        h = p.groupby(["attack", "model"])["recall"].mean().unstack(); seen = p.groupby("attack")["seen_in_train"].first()
        h.index = [f"{i}{'' if seen[i] else ' (unseen in train)'}" for i in h.index]
        fig, ax = plt.subplots(figsize=(7, 0.4 * len(h) + 1.5)); im = ax.imshow(h.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(h.shape[1])); ax.set_xticklabels(h.columns, rotation=45); ax.set_yticks(range(len(h))); ax.set_yticklabels(h.index)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]): ax.text(j, i, f"{h.values[i,j]:.2f}", ha="center", va="center", color="w", fontsize=7)
        fig.colorbar(im, label="recall"); fig.tight_layout(); fig.savefig(fig_dir / f"fig5_per_attack_{tag}.png", dpi=200); plt.close(fig)
(res / "report_tables.md").write_text("\n".join(md)); print("\n".join(md)[:3500]); print("figures in figures/, tables in", tab)
