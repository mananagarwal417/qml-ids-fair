"""Main experiment: every model x seed on one prepared dataset. Resumable: finished (seed) blocks are skipped."""
import sys, pathlib, argparse, logging, warnings, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from qidsfair.utils import load_config, parse_seeds, ensure_dir, seed_everything, timer, dump_json, env_info
from qidsfair import metrics as M, models as MD, prep as P

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("run")
for _n in ("qiskit", "stevedore", "qiskit_aer", "qiskit_machine_learning"): logging.getLogger(_n).setLevel(logging.WARNING)
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--split-mode", default=None); ap.add_argument("--seeds", default=None)
ap.add_argument("--no-vqc", action="store_true"); ap.add_argument("--no-full", action="store_true")
a = ap.parse_args(); cfg = load_config(a.config)
mode = a.split_mode or cfg["split"]["mode"]
tag = f"{a.dataset}_{mode}"; res_dir = ensure_dir(f"results/{tag}"); pred_dir = ensure_dir(res_dir / "scores")
Z = np.load(ensure_dir(f"data/processed/{tag}") / "arrays.npz", allow_pickle=True)
sel = Z["sel"]; Xtr_all, Xva_all, Xte_all = Z["Xtr"], Z["Xva"], Z["Xte"]
ytr_all, yva_all, yte = Z["ytr"], Z["yva"], Z["yte"]; ate = Z["ate"]; train_attacks = set(Z["atr"]) - {"Benign"}
Xte = Xte_all[:, sel]; seeds = parse_seeds(a.seeds if a.seeds else cfg["seeds"]["main"])
S, T = cfg["sampling"], cfg["tuning"]; rt = T["recall_target"]
dump_json({"config": cfg, "env": env_info()}, res_dir / "run_manifest.json")
csv = res_dir / "metrics_per_seed.csv"; pa_csv = res_dir / "per_attack.csv"; diag_csv = res_dir / "kernel_diagnostics.csv"
done = set(pd.read_csv(csv)["seed"]) if csv.exists() else set()
rows, pa_rows, diag_rows = [], [], []; test_cache = {}

def record(seed, variant, model, nfeat, ntr, s_val, s_te, y_val, fit_s, extra=None, best=None):
    r = M.evaluate(y_val, s_val, yte, s_te, rt)
    r.update(dataset=a.dataset, split_mode=mode, seed=seed, variant=variant, model=model, n_features=nfeat,
             n_train=ntr, fit_time_s=fit_s, best_params=json.dumps(best, default=str), **(extra or {}))
    rows.append(r)
    pa = M.per_attack_recall(ate, yte, s_te, r["thr_f1"], train_attacks)
    pa.insert(0, "seed", seed); pa.insert(1, "variant", variant); pa.insert(2, "model", model); pa_rows.append(pa)
    np.save(pred_dir / f"{variant}_{model}_seed{seed}_test.npy", s_te.astype(np.float32))
    log.info("seed %d %-9s %-8s PR-AUC %.3f F1 %.3f FAR@95R %.3f", seed, variant, model, r["pr_auc"], r["f1_macro"], r["far_at_valthr_recall95"])

vqc_params = json.load(open(res_dir / 'vqc_tuned.json'))['vqc_params'] if (res_dir / 'vqc_tuned.json').exists() else None   # frozen across resumed runs
for seed in seeds:
    if seed in done: log.info("seed %d already done, skipping", seed); continue
    seed_everything(seed); rows.clear(); pa_rows.clear(); diag_rows.clear()
    itr = P.stratified_subsample(ytr_all, S["n_train"], seed)
    iva = P.stratified_subsample(yva_all, S["n_val"], seed + 1000)
    Xtr, ytr, Xva, yva = Xtr_all[itr][:, sel], ytr_all[itr], Xva_all[iva][:, sel], yva_all[iva]
    # ---- classical, sub-sampled (same rows as the quantum kernel)
    for m in MD.CLASSICAL:
        with timer() as t: mod, best, _ = MD.tune_classical(m, Xtr, ytr, Xva, yva, seed, T["n_trials"])
        record(seed, "sub", m, len(sel), len(Xtr), MD.score(mod, Xva), MD.score(mod, Xte), yva, t["s"], best=best)
    # ---- quantum kernel SVM, same rows
    with timer() as t: q = MD.tune_qsvm(Xtr, ytr, Xva, yva, Xte, cfg["quantum"], seed, T["n_trials"], test_cache)
    record(seed, "sub", "qsvm", len(sel), len(Xtr), q["s_val"], q["s_test"], yva, t["s"], best=q["best_params"],
           extra={"kernel_pairs": q["kernel_pairs"]})
    for g, d in q["diag"].items(): diag_rows.append({"seed": seed, "bandwidth": g, **d})
    # ---- parity variant: class-balanced rows shared by VQC and every model
    ib = P.stratified_subsample(ytr, S["n_train_parity"], seed, balanced=True)
    Xb, yb = Xtr[ib], ytr[ib]
    for m in MD.CLASSICAL:
        with timer() as t: mod, best, _ = MD.tune_classical(m, Xb, yb, Xva, yva, seed, T["n_trials"])
        record(seed, "parity", m, len(sel), len(Xb), MD.score(mod, Xva), MD.score(mod, Xte), yva, t["s"], best=best)
    with timer() as t: q = MD.tune_qsvm(Xb, yb, Xva, yva, Xte, cfg["quantum"], seed, T["n_trials"], test_cache)
    record(seed, "parity", "qsvm", len(sel), len(Xb), q["s_val"], q["s_test"], yva, t["s"], best=q["best_params"],
           extra={"kernel_pairs": q["kernel_pairs"]})
    if not a.no_vqc:
        cv = cfg["quantum"]["vqc"]
        if vqc_params is None:                      # tuned once (first seed of this run), frozen afterwards
            vqc_params, bv = MD.tune_vqc(Xb, yb, Xva, yva, cv, seed, T["vqc_trials"]); dump_json({"vqc_params": vqc_params, "val_pr_auc": bv}, res_dir / "vqc_tuned.json")
        with timer() as t:
            vqc = MD.fit_vqc(Xb, yb, vqc_params, cv, seed)
            sv = MD.vqc_scores(vqc, vqc_params["scale"] * np.pi * Xva); st = MD.vqc_scores(vqc, vqc_params["scale"] * np.pi * Xte)
        np.save(res_dir / f"vqc_weights_seed{seed}.npy", np.asarray(vqc.weights))
        record(seed, "parity", "vqc", len(sel), len(Xb), sv, st, yva, t["s"], best=vqc_params,
               extra={"circuit_evals": int(cv["maxiter"] * len(Xb))})
    # ---- classical on MORE data / MORE features (cost of sub-sampling and of 8-feature reduction)
    if not a.no_full and seed in cfg["seeds"]["full_variant"]:
        cap = S["full_train_cap"]; ifull = P.stratified_subsample(ytr_all, cap, seed)
        Xf, yf = Xtr_all[ifull], ytr_all[ifull]
        for m in ("hgb", "rf"):
            with timer() as t: mod, best, _ = MD.tune_classical(m, Xf[:, sel], yf, Xva_all[:, sel], yva_all, seed, T["n_trials"])
            record(seed, "full", m, len(sel), len(Xf), MD.score(mod, Xva_all[:, sel]), MD.score(mod, Xte), yva_all, t["s"], best=best)
        with timer() as t: mod, best, _ = MD.tune_classical("hgb", Xf, yf, Xva_all, yva_all, seed, T["n_trials"])
        record(seed, "full_allfeat", "hgb", Xf.shape[1], len(Xf), MD.score(mod, Xva_all), MD.score(mod, Xte_all), yva_all, t["s"], best=best)
    pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
    pd.concat(pa_rows).to_csv(pa_csv, mode="a", header=not pa_csv.exists(), index=False)
    pd.DataFrame(diag_rows).to_csv(diag_csv, mode="a", header=not diag_csv.exists(), index=False)
log.info("finished -> %s", csv)
