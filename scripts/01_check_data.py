"""Verify raw files exist and record SHA-256 checksums (data are NOT committed to Git)."""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qidsfair.utils import load_config, sha256_file, ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args(); cfg = load_config(a.config)
lines = []
for name in ("unsw", "cic"):
    d = ROOT / cfg["datasets"][name]["raw_dir"]
    files = sorted(d.glob("*.csv")) if d.exists() else []
    print(f"[{name}] {d}: {len(files)} csv files")
    for f in files:
        h = sha256_file(f); lines.append(f"{h}  {f.relative_to(ROOT)}"); print("   ", h[:16], f.name, f"{f.stat().st_size/1e6:.1f} MB")
    if not files:
        print("    MISSING -> follow DATA_SOURCES.md")
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
print("wrote data/CHECKSUMS.sha256 (commit this file, not the data). Record download date + licence in DATA_SOURCES.md")
