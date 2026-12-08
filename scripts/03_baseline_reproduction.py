"""Activity 1 baseline: three checks against references that do not depend on the IDS data.
 (a) Aer-statevector Gram vs the ANALYTIC kernel of the RY product map: prod_i cos^2((x_i-y_i)/2)
 (b) fast exact path vs Qiskit-ML FidelityQuantumKernel (ideal sampler) on the ZZ map
 (c) Qiskit-ML tutorial-style QSVC on ad_hoc_data (qualitative reproduction; compare with the tutorial page)
Tolerances are stated and asserted. Output: results/baseline/baseline_log.json + fig_baseline_kernel.png"""
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.svm import SVC
from qidsfair import kernels as K
from qidsfair.utils import ensure_dir, dump_json, env_info

out = ensure_dir("results/baseline"); log = {"env": env_info()}
rng = np.random.default_rng(0); n = 6
X = rng.uniform(0, np.pi, (30, n))
# (a) analytic reference
fm = K.build_feature_map("angle", n)
G = K.gram(K.statevectors(fm, X))
ana = np.prod(np.cos((X[:, None, :] - X[None, :, :]) / 2) ** 2, axis=2)
err_a = float(np.abs(G - ana).max()); log["a_max_abs_err_vs_analytic"] = err_a; assert err_a < 1e-10, err_a
# (b) Qiskit-ML kernel (ideal, exact-probability sampler) vs fast path, ZZ map, 4 qubits
fm4 = K.build_feature_map("zz", 4, 2, "linear"); X4 = rng.uniform(0, np.pi, (8, 4))
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute
Kq = FidelityQuantumKernel(feature_map=fm4, fidelity=ComputeUncompute(sampler=StatevectorSampler(default_shots=2**20, seed=1))).evaluate(X4)
Kf = K.gram(K.statevectors(fm4, X4))
err_b = float(np.abs(Kq - Kf).max()); log["b_max_abs_err_vs_qiskit_ml(2^20 shots)"] = err_b; assert err_b < 5e-3, err_b
# (c) QSVC on ad_hoc_data
try:
    from qiskit_machine_learning.datasets import ad_hoc_data
    Xa, ya, Xt, yt = ad_hoc_data(training_size=20, test_size=5, n=2, gap=0.3, one_hot=False)
    fm2 = K.build_feature_map("zz", 2, 2, "linear")
    Str = K.statevectors(fm2, Xa); Ste = K.statevectors(fm2, Xt)
    q = SVC(kernel="precomputed").fit(K.gram(Str), ya); acc_q = float(q.score(K.gram(Ste, Str), yt))
    c = SVC(kernel="rbf").fit(Xa, ya); acc_c = float(c.score(Xt, yt))
    log["c_adhoc_qsvc_test_acc"], log["c_adhoc_rbf_test_acc"] = acc_q, acc_c
except Exception as e:
    log["c_adhoc"] = f"skipped: {e!r}"
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(7, 3)); ax[0].imshow(G, vmin=0, vmax=1); ax[0].set_title("Aer exact Gram")
ax[1].imshow(ana, vmin=0, vmax=1); ax[1].set_title("analytic kernel"); fig.suptitle("RY product map, 6 qubits, 30 points")
fig.tight_layout(); fig.savefig("figures/fig_baseline_kernel.png", dpi=200)
dump_json(log, out / "baseline_log.json"); print({k: v for k, v in log.items() if k != "env"})
