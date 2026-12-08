"""Activity 1, step 1: the smoke test from Annexure A + environment capture. Save the output in your log."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qidsfair.utils import env_info, dump_json, ensure_dir

qc = QuantumCircuit(2, 2); qc.h(0); qc.cx(0, 1); qc.measure([0, 1], [0, 1])
sim = AerSimulator(seed_simulator=7)
counts = sim.run(transpile(qc, sim), shots=1000).result().get_counts()
print("Bell counts:", counts)
assert set(counts) <= {"00", "11"}, "01/10 outcomes appear: something is wrong"
assert abs(counts.get("00", 0) - 500) < 100, "not roughly half 00 / half 11"
out = ensure_dir("results/env")
info = env_info(); info["smoke_counts"] = counts
dump_json(info, out / "environment.json")
print("OK. wrote results/env/environment.json")
for k, v in info["packages"].items():
    print(f"  {k:26s}{v}")
