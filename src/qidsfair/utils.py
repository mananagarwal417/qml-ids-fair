"""Small helpers: config loading, seeding, environment capture, hashing, timing."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]

PACKAGES = ["qiskit", "qiskit-aer", "qiskit-machine-learning", "qiskit-algorithms",
            "qiskit-ibm-runtime", "numpy", "scipy", "pandas", "scikit-learn",
            "optuna", "matplotlib", "PyYAML", "joblib"]


def load_config(path: str | os.PathLike = "configs/default.yaml") -> dict:
    """Load a YAML config. A config may contain `extends: other.yaml` (deep merge)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p) as fh:
        cfg = yaml.safe_load(fh)
    base = cfg.pop("extends", None)
    if base:
        parent = load_config(p.parent / base)
        cfg = _deep_merge(parent, cfg)
    return cfg


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def parse_seeds(spec) -> list[int]:
    """'0-19' -> [0..19]; '0,3,5' -> [0,3,5]; 7 -> [7]; list -> list."""
    if isinstance(spec, (list, tuple)):
        return [int(s) for s in spec]
    if isinstance(spec, int):
        return [spec]
    out: list[int] = []
    for part in str(spec).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    os.environ["PYTHONHASHSEED"] = str(seed)


def package_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "not-a-git-repo"


def env_info() -> dict:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "git_commit": git_commit(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def timer():
    t = {"s": 0.0}
    t0 = time.perf_counter()
    try:
        yield t
    finally:
        t["s"] = time.perf_counter() - t0


def ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_json(obj, path) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
