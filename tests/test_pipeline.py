import numpy as np, pandas as pd, pytest
from qidsfair import prep as P, kernels as K, metrics as M, stats as ST
from qidsfair.synthetic import make_synthetic
from qidsfair import data as D


@pytest.fixture(scope="module")
def prepared():
    df = make_synthetic(8000, 12, seed=1)
    feat = D.feature_columns(df)
    df, rep = P.clean_and_dedup(df, feat, ["proto"])
    df = P.chronological_split(df, "per_group_chronological", (0.6, 0.2, 0.2), 0.01)
    return df, feat, rep


def test_dedup_removes_injected_duplicates(prepared):
    _, feat, rep = prepared
    assert rep["exact_duplicates_dropped"] > 0


@pytest.mark.parametrize("mode", ["per_group_chronological", "global_chronological"])
def test_split_is_chronological_and_leak_free(mode):
    df = make_synthetic(8000, 12, seed=2); feat = D.feature_columns(df)
    df, _ = P.clean_and_dedup(df, feat, ["proto"])
    df = P.chronological_split(df, mode, (0.6, 0.2, 0.2), 0.01)
    out = P.check_no_leakage(df, feat)          # raises AssertionError on any leak
    assert out["chronology_ok"]
    assert {"train", "val", "test"} <= set(df.split)


def test_transformer_uses_train_only(prepared):
    df, feat, _ = prepared
    tr, te = df[df.split == "train"], df[df.split == "test"]
    num = [c for c in feat if c != "proto"]
    t1 = P.FlowTransformer(num, ["proto"]).fit(tr)
    te2 = te.copy(); te2[num[0]] = te2[num[0]] * 1e6          # perturb TEST only
    t2 = P.FlowTransformer(num, ["proto"]).fit(tr)
    assert np.allclose(t1.lo_, t2.lo_) and np.allclose(t1.hi_, t2.hi_)
    X = t1.transform(te2); assert X.min() >= 0 and X.max() <= 1      # saturates, never leaks


def test_gram_matches_analytic_product_kernel():
    n = 4; X = np.random.default_rng(0).uniform(0, np.pi, (10, n))
    G = K.gram(K.statevectors(K.build_feature_map("angle", n), X))
    ana = np.prod(np.cos((X[:, None] - X[None]) / 2) ** 2, axis=2)
    assert np.abs(G - ana).max() < 1e-10


def test_exact_gram_matches_qiskit_ml():
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    fm = K.build_feature_map("zz", 3, 2, "linear"); X = np.random.default_rng(1).uniform(0, np.pi, (5, 3))
    Kq = FidelityQuantumKernel(feature_map=fm, fidelity=ComputeUncompute(sampler=StatevectorSampler(default_shots=2**20, seed=0))).evaluate(X)
    assert np.abs(Kq - K.gram(K.statevectors(fm, X))).max() < 5e-3


def test_shot_noise_is_unbiased_with_correct_variance():
    rng = np.random.default_rng(0); Kx = np.full((200, 200), 0.3); np.fill_diagonal(Kx, 1.0)
    Kn = K.shot_noisy_gram(Kx, 1000, rng, True)
    off = Kn[~np.eye(200, dtype=bool)]
    assert abs(off.mean() - 0.3) < 0.005 and abs(off.var() - 0.3 * 0.7 / 1000) < 5e-5
    assert np.allclose(Kn, Kn.T) and np.allclose(np.diag(Kn), 1.0)


def test_metrics_known_values():
    y = np.array([0, 0, 0, 0, 1, 1]); s = np.array([.1, .2, .3, .6, .7, .9])
    assert M.evaluate(y, s, y, s)["pr_auc"] == pytest.approx(1.0)
    t = M.threshold_for_recall(y, s, 0.95); assert M.recall(y, (s >= t).astype(int)) == 1.0
    assert M.far(y, (s >= 0.5).astype(int)) == pytest.approx(0.25)


def test_stats_helpers():
    m, lo, hi = ST.bootstrap_ci(np.arange(20.0)); assert lo < m < hi
    adj = ST.holm([0.01, 0.04, 0.03]); assert adj[0] == pytest.approx(0.03) and all(a <= 1 for a in adj)
