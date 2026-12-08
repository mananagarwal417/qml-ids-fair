"""Aer noise models. Every model is fully described by a small dict so it can be written in the report.

A result under one of these models is a statement about THAT model, not about real hardware.
Noise is attached to the logical gates used by the circuits (h, p, rz, ry, rx, sx, x, cx); circuits
are not transpiled to a hardware basis, so real devices would add routing and basis-gate overhead.
"""
from __future__ import annotations

import logging
import statistics

from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error

log = logging.getLogger("qidsfair.noise")

ONE_Q = ["h", "p", "rz", "ry", "rx", "sx", "x", "u1", "u2", "u3"]
TWO_Q = ["cx"]


def depolarizing_model(p2: float, p1: float | None = None, p_readout: float = 0.0) -> NoiseModel:
    p1 = p2 / 10.0 if p1 is None else p1
    nm = NoiseModel(basis_gates=ONE_Q + TWO_Q)
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ONE_Q)
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), TWO_Q)
    if p_readout > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]]))
    return nm


def thermal_model(t1: float, t2: float, t_1q: float, t_2q: float, p_readout: float = 0.0) -> NoiseModel:
    """T1, T2, gate times in seconds. Requires T2 <= 2*T1."""
    t2 = min(t2, 2 * t1)
    e1 = thermal_relaxation_error(t1, t2, t_1q)
    e2 = thermal_relaxation_error(t1, t2, t_2q).tensor(thermal_relaxation_error(t1, t2, t_2q))
    nm = NoiseModel(basis_gates=ONE_Q + TWO_Q)
    nm.add_all_qubit_quantum_error(e1, ONE_Q)
    nm.add_all_qubit_quantum_error(e2, TWO_Q)
    if p_readout > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]]))
    return nm


def fake_backend_median_params(name: str = "FakeSherbrooke") -> dict:
    """Median calibration numbers of a fake backend (no IBM account needed)."""
    import qiskit_ibm_runtime.fake_provider as fp
    backend = getattr(fp, name)()
    t = backend.target
    two = next(g for g in ("ecr", "cz", "cx") if g in t.operation_names)

    def med(vals):
        vals = [v for v in vals if v]
        return statistics.median(vals)

    return {
        "backend": name,
        "p1": med([p.error for p in t["sx"].values() if p and p.error is not None]),
        "p2": med([p.error for p in t[two].values() if p and p.error is not None]),
        "p_readout": med([p.error for p in t["measure"].values() if p and p.error is not None]),
        "t_1q": med([p.duration for p in t["sx"].values() if p]),
        "t_2q": med([p.duration for p in t[two].values() if p]),
        "t1": med([q.t1 for q in t.qubit_properties if q]),
        "t2": med([q.t2 for q in t.qubit_properties if q]),
        "two_qubit_gate_in_backend": two,
    }


def fake_median_model(params: dict) -> NoiseModel:
    """Uniform model built from the fake backend's median depolarising error, T1/T2 and readout error."""
    nm = NoiseModel(basis_gates=ONE_Q + TWO_Q)
    e1 = depolarizing_error(params["p1"], 1).compose(thermal_relaxation_error(params["t1"], min(params["t2"], 2 * params["t1"]), params["t_1q"]))
    tr = thermal_relaxation_error(params["t1"], min(params["t2"], 2 * params["t1"]), params["t_2q"])
    e2 = depolarizing_error(params["p2"], 2).compose(tr.tensor(tr))
    nm.add_all_qubit_quantum_error(e1, ONE_Q)
    nm.add_all_qubit_quantum_error(e2, TWO_Q)
    pr = params["p_readout"]
    nm.add_all_qubit_readout_error(ReadoutError([[1 - pr, pr], [pr, 1 - pr]]))
    return nm


def build_noise(spec: dict) -> tuple[NoiseModel | None, dict]:
    """spec examples (from configs): {name, kind: none|depolarizing|thermal|fake_median, ...}.
    Returns (noise_model, description_dict) - the description is what you print in the report."""
    kind = spec["kind"]
    if kind == "none":
        return None, {"name": spec["name"], "kind": "none (shot noise only)"}
    if kind == "depolarizing":
        return depolarizing_model(spec["p2"], spec.get("p1"), spec.get("p_readout", 0.0)), dict(spec)
    if kind == "thermal":
        return thermal_model(spec["t1"], spec["t2"], spec["t_1q"], spec["t_2q"], spec.get("p_readout", 0.0)), dict(spec)
    if kind == "fake_median":
        try:
            params = fake_backend_median_params(spec.get("backend", "FakeSherbrooke"))
        except Exception as exc:               # backend missing in this qiskit-ibm-runtime version
            log.warning("fake backend unavailable (%s); using documented fallback parameters", exc)
            params = {"backend": "fallback", "p1": 2.4e-4, "p2": 7.8e-3, "p_readout": 0.02, "t_1q": 5.7e-8,
                      "t_2q": 5.3e-7, "t1": 2.8e-4, "t2": 1.7e-4, "two_qubit_gate_in_backend": "ecr"}
        return fake_median_model(params), {"name": spec["name"], "kind": kind, **params}
    raise ValueError(kind)
