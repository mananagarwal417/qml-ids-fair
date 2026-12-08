"""Noise study. (1) shot noise at full scale (exact binomial simulation of the compute-uncompute estimator);
(2) gate noise at SMALL scale with real Qiskit-ML kernels on Aer density matrices; VQC inference under noise.
Threshold-free metrics (PR-AUC, ROC-AUC) are used in (2) because the validation set is tiny."""
import sys, pathlib, argparse, logging, warnings, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC
from qidsfair.utils import load_config, parse_seeds, ensure_dir, dump_json, timer
from qidsfair import kernels as K, metrics as M, models as MD, noise as N, prep as P

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("noise")
for _n in ("qiskit", "stevedore", "qiskit_aer", "qiskit_machine_learning"): logging.getLogger(_n).setLevel(logging.WARNING)
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--split-mode", default=None); ap.add_argument("--seeds", default=None)
ap.add_argument("--skip-gates", action="store_true"); ap.add_argument("--skip-vqc", action="store_true")
a = ap.parse_args(); cfg = load_config(a.config); mode = a.split_mode or cfg["split"]["mode"]
tag = f"{a.dataset}_{mode}"; res = ensure_dir(f"results/{tag}")
Z = np.load(f"data/processed/{tag}/arrays.npz", allow_pickle=True); sel = Z["sel"]
Xtr_all, Xva_all, Xte = Z["Xtr"], Z["Xva"], Z["Xte"][:, sel]; ytr_all, yva_all, yte = Z["ytr"], Z["yva"], Z["yte"]
main = pd.read_csv(res / "metrics_per_seed.csv"); S, cq, nz = cfg["sampling"], cfg["quantum"], cfg["noise"]
seeds = parse_seeds(a.seeds if a.seeds else cfg["seeds"]["noise"]); n_q = len(sel)
fm = K.build_feature_map(cq["feature_map"], n_q, cq["reps"], cq["entanglement"])

def best(seed, model, variant="sub"):
    r = main[(main.seed == seed) & (main.model == model) & (main.variant == variant)].iloc[0]
    return json.loads(r.best_params)

shot_rows, gate_rows, vqc_rows = [], [], []
for seed in seeds:
    itr = P.stratified_subsample(ytr_all, S["n_train"], seed); iva = P.stratified_subsample(yva_all, S["n_val"], seed + 1000)
    Xtr, ytr, Xva, yva = Xtr_all[itr][:, sel], ytr_all[itr], Xva_all[iva][:, sel], yva_all[iva]
    bp = best(seed, "qsvm"); g, C = bp["bandwidth"], bp["C"]
    # ---------------- (1) shot noise, full scale
    nt = min(nz["shot_study_n_test"], len(Xte)); Xs, ys = Xte[:nt], yte[:nt]
    S_tr = K.statevectors(fm, g * np.pi * Xtr); S_va = K.statevectors(fm, g * np.pi * Xva); S_te = K.statevectors(fm, g * np.pi * Xs)
    Ktr, Kva, Kte = K.gram(S_tr), K.gram(S_va, S_tr), K.gram(S_te, S_tr)
    for shots in [None] + list(nz["shots_grid"]):
        rng = np.random.default_rng(seed * 100003 + (shots or 0))
        a_, b_, c_ = (Ktr, Kva, Kte) if shots is None else (K.shot_noisy_gram(Ktr, shots, rng, True),
                                                             K.shot_noisy_gram(Kva, shots, rng, False), K.shot_noisy_gram(Kte, shots, rng, False))
        m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(a_, ytr)
        r = M.evaluate(yva, m.decision_function(b_), ys, m.decision_function(c_), cfg["tuning"]["recall_target"])
        shot_rows.append({"seed": seed, "shots": shots if shots else 0, "pr_auc": r["pr_auc"], "f1_macro": r["f1_macro"],
                          "far_at_valthr_recall95": r["far_at_valthr_recall95"], "n_test": nt})
    log.info("seed %d shot study done", seed)
    # ---------------- (2) gate noise, small scale
    gs = nz["gate_study"]; ntr, nte = gs["n_train"], gs["n_test"]
    jb = P.stratified_subsample(ytr, ntr, seed + 7, balanced=True); Xg, yg = Xtr[jb], ytr[jb]
    jt = P.stratified_subsample(yte, nte, seed + 9, balanced=True); Xgt, ygt = Xte[jt], yte[jt]
    if len(set(ygt)) < 2 or len(set(yg)) < 2:
        log.warning("seed %d: single-class tiny set, skipping gate study", seed); continue
    # classical comparators on the same tiny rows, with their main-run hyper-parameters
    for name in ("rbf_svm", "hgb"):
        mod = MD._fit(name, MD._make(name, best(seed, name), seed), Xg, yg); sc = MD.score(mod, Xgt)
        gate_rows.append({"seed": seed, "model": name, "noise": "classical", "pr_auc": average_precision_score(ygt, sc), "roc_auc": roc_auc_score(ygt, sc)})
    if not a.skip_gates:
        for spec in nz["levels"]:
            nm, desc = N.build_noise(spec)
            with timer() as t:
                Ktr_n = K.qiskit_ml_kernel(fm, g * np.pi * Xg, None, gs["shots"], seed, nm)
                Kte_n = K.qiskit_ml_kernel(fm, g * np.pi * Xgt, g * np.pi * Xg, gs["shots"], seed, nm)
            m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr_n, yg); sc = m.decision_function(Kte_n)
            gate_rows.append({"seed": seed, "model": "qsvm", "noise": spec["name"], "pr_auc": average_precision_score(ygt, sc),
                              "roc_auc": roc_auc_score(ygt, sc), "offdiag_var": K.kernel_diagnostics(Ktr_n, yg)["offdiag_var"],
                              "seconds": t["s"], "noise_desc": json.dumps(desc, default=str)})
            log.info("seed %d qsvm gate noise %-13s PR-AUC %.3f (%.0fs)", seed, spec["name"], gate_rows[-1]["pr_auc"], t["s"])
    # ---------------- VQC inference under noise (weights trained noiselessly in script 04)
    wf = res / f"vqc_weights_seed{seed}.npy"
    if not a.skip_vqc and wf.exists() and (res / "vqc_tuned.json").exists():
        vp = json.load(open(res / "vqc_tuned.json"))["vqc_params"]; w = np.load(wf)
        vqc0 = MD.build_vqc(n_q, vp["fm_name"], 1, vp["ansatz_reps"], 1, 64, seed)
        ne = min(gs["vqc_n_eval"], len(Xte)); je = P.stratified_subsample(yte, ne, seed + 11); Xe, ye = vp["scale"] * np.pi * Xte[je], yte[je]
        if len(set(ye)) > 1:
            for spec in nz["levels"]:
                nm, _ = N.build_noise(spec)
                sc = MD.vqc_scores(vqc0, Xe, nm, gs["shots"], seed, weights=w)
                vqc_rows.append({"seed": seed, "model": "vqc", "noise": spec["name"], "pr_auc": average_precision_score(ye, sc), "roc_auc": roc_auc_score(ye, sc)})
            log.info("seed %d VQC noise done", seed)
pd.DataFrame(shot_rows).to_csv(res / "noise_shots.csv", index=False)
pd.DataFrame(gate_rows + vqc_rows).to_csv(res / "noise_gates.csv", index=False)
dump_json([N.build_noise(s)[1] for s in nz["levels"]], res / "noise_models_used.json")
log.info("wrote noise_shots.csv, noise_gates.csv, noise_models_used.json")
