"""Quantum fidelity kernels, k(x,y) = |<phi(x)|phi(y)>|^2.

Three evaluation paths, all validated against each other in tests/:

  exact   : Aer statevectors of phi(x) for every point (ONE circuit, batched parameter binds), then a
            matrix product. Identical to Qiskit-ML FidelityQuantumKernel with an ideal sampler,
            but O(n) simulations instead of O(n^2).
  shots   : the compute-uncompute estimator returns Binomial(shots, k)/shots for each pair, so shot
            noise is simulated exactly by sampling from that binomial (independent per pair).
  gates   : real Qiskit-ML FidelityQuantumKernel + ComputeUncompute + Aer SamplerV2 with an Aer
            NoiseModel (slow, O(n^2) circuits, used for small sub-samples only).
"""
from __future__ import annotations

import warnings

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import zz_feature_map
from qiskit_aer import AerSimulator


# ------------------------------------------------------------------ feature maps
def build_feature_map(name: str, n_qubits: int, reps: int = 2, entanglement: str = "linear") -> QuantumCircuit:
    if name == "zz":
        return zz_feature_map(n_qubits, reps=reps, entanglement=entanglement)
    if name == "angle":                              # product state, one RY per qubit
        x = ParameterVector("x", n_qubits)
        qc = QuantumCircuit(n_qubits, name="AngleMap")
        for i in range(n_qubits):
            qc.ry(x[i], i)
        return qc
    raise ValueError(f"unknown feature map {name}")


def _ordered_params(fm: QuantumCircuit):
    return sorted(fm.parameters, key=lambda p: p.index)


# ------------------------------------------------------------------ exact path
def statevectors(fm: QuantumCircuit, angles: np.ndarray, seed: int = 0, batch: int = 2000) -> np.ndarray:
    """|phi(x_i)> for all rows of `angles` (n, n_qubits) -> complex array (n, 2**n_qubits)."""
    n, d = angles.shape
    params = _ordered_params(fm)
    assert len(params) == d, f"feature map has {len(params)} parameters, data has {d} columns"
    qc = fm.copy()
    qc.save_statevector()
    sim = AerSimulator(method="statevector", seed_simulator=seed)
    tqc = transpile(qc, sim, optimization_level=0)
    out = np.empty((n, 2 ** fm.num_qubits), dtype=np.complex128)
    for s in range(0, n, batch):
        a = angles[s:s + batch]
        binds = [{p: a[:, j].tolist() for j, p in enumerate(params)}]
        res = sim.run(tqc, parameter_binds=binds).result()
        for i in range(len(a)):
            out[s + i] = np.asarray(res.data(i)["statevector"])
    return out


def gram(SA: np.ndarray, SB: np.ndarray | None = None) -> np.ndarray:
    """Fidelity Gram matrix from state arrays."""
    SB = SA if SB is None else SB
    return np.abs(SA.conj() @ SB.T) ** 2


# ------------------------------------------------------------------ shot-noise path
def shot_noisy_gram(K: np.ndarray, shots: int, rng: np.random.Generator, symmetric: bool) -> np.ndarray:
    p = np.clip(K, 0.0, 1.0)
    if not symmetric:
        return rng.binomial(shots, p) / shots
    n = K.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = rng.binomial(shots, p[iu]) / shots
    out = np.eye(n)
    out[iu] = vals
    out[(iu[1], iu[0])] = vals
    return out


# ------------------------------------------------------------------ gate-noise path (Qiskit-ML)
def qiskit_ml_kernel(fm: QuantumCircuit, XA: np.ndarray, XB: np.ndarray | None, shots: int, seed: int,
                     noise_model=None, method: str = "density_matrix") -> np.ndarray:
    """Real Qiskit-ML kernel evaluated on Aer. noise_model=None -> shot noise only."""
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.state_fidelities import ComputeUncompute

    backend_options = {"method": method if noise_model is not None else "statevector"}
    if noise_model is not None:
        backend_options["noise_model"] = noise_model
    sampler = AerSamplerV2(default_shots=shots, seed=seed, options={"backend_options": backend_options})
    qk = FidelityQuantumKernel(feature_map=fm, fidelity=ComputeUncompute(sampler=sampler))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return qk.evaluate(XA, XB) if XB is not None else qk.evaluate(XA)


# ------------------------------------------------------------------ diagnostics
def kernel_diagnostics(K: np.ndarray, y: np.ndarray) -> dict:
    """Concentration (variance of off-diagonal entries) and uncentred kernel-target alignment."""
    n = K.shape[0]
    off = K[~np.eye(n, dtype=bool)]
    yy = np.where(y == 1, 1.0, -1.0)
    T = np.outer(yy, yy)
    kta = float((K * T).sum() / (np.linalg.norm(K) * np.linalg.norm(T) + 1e-12))
    return {"offdiag_mean": float(off.mean()), "offdiag_var": float(off.var()), "kta": kta}
