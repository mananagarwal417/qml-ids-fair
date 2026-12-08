"""Dataset loaders. Every loader returns a DataFrame with the SAME schema:

    feature columns ........ numeric (and a few categorical) raw flow features
    timestamp .............. float seconds since epoch (used ONLY for ordering/splitting)
    group .................. capture-day / source-file id (splits are made inside each group)
    attack_cat ............. 'Benign' or the attack family name (used ONLY for error analysis)
    label .................. 0 = benign, 1 = attack (the binary target)

Identifier columns (IP addresses, ports, flow ids) and the timestamp are never used as features.
Raw data are NOT in Git: see DATA_SOURCES.md for download links and licence notes.
"""
from __future__ import annotations

import glob
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .synthetic import make_synthetic
from .utils import ROOT

log = logging.getLogger("qidsfair.data")

# --------------------------------------------------------------------------------------------
# UNSW-NB15  (raw CSV files UNSW-NB15_1.csv ... _4.csv have NO header row; 49 columns)
# Names below follow NUSW-NB15_features.csv. VERIFY against the features file you downloaded.
# --------------------------------------------------------------------------------------------
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl",
    "dttl", "sloss", "dloss", "service", "Sload", "Dload", "Spkts", "Dpkts", "swin", "dwin",
    "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "Sjit", "Djit",
    "Stime", "Ltime", "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports",
    "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "attack_cat", "Label",
]
UNSW_ID_COLS = ["srcip", "sport", "dstip", "dsport", "Stime", "Ltime"]
UNSW_CATEGORICAL = ["proto", "state", "service"]


def load_unsw(raw_dir: str | Path, max_rows_per_group: int | None = None, seed: int = 0) -> pd.DataFrame:
    raw_dir = _abs(raw_dir)
    files = sorted(glob.glob(str(raw_dir / "UNSW-NB15_[1-4].csv")))
    if not files:
        raise FileNotFoundError(f"No UNSW-NB15_[1-4].csv in {raw_dir}. See DATA_SOURCES.md.")
    frames = []
    for f in files:
        log.info("reading %s", f)
        df = pd.read_csv(f, header=None, names=UNSW_COLUMNS, low_memory=False,
                         encoding="latin-1", na_values=[" ", ""])
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_numeric(df["Stime"], errors="coerce")
    df["label"] = pd.to_numeric(df["Label"], errors="coerce")
    cat = df["attack_cat"].fillna("Benign").astype(str).str.strip().replace({"": "Benign", "Backdoors": "Backdoor"})
    cat[df["label"] == 0] = "Benign"
    df["attack_cat"] = cat
    # capture group = calendar day (UTC) of the flow start; the dataset has two capture sessions
    df["group"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["timestamp", "label", "group"]).copy()
    df["label"] = df["label"].astype(int)
    for c in UNSW_CATEGORICAL:
        df[c] = df[c].astype(str).str.strip().str.lower()
    df = df.drop(columns=UNSW_ID_COLS + ["Label"])
    return _thin(df, max_rows_per_group, seed)


# --------------------------------------------------------------------------------------------
# CSE-CIC-IDS2018 ("Processed Traffic Data for ML Algorithms": one CSV per capture day)
# Known quirks handled here: repeated header rows inside a file, Infinity/NaN in rate columns,
# differing timestamp formats, one file with extra identifier columns.
# --------------------------------------------------------------------------------------------
CIC_ID_COLS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port"]
CIC_TIME_FORMATS = ["%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y %I:%M:%S %p",
                    "%Y-%m-%d %H:%M:%S"]


def _parse_time(s: pd.Series) -> pd.Series:
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in CIC_TIME_FORMATS:
        todo = out.isna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out


def load_cic(raw_dir: str | Path, max_rows_per_group: int | None = None, seed: int = 0) -> pd.DataFrame:
    raw_dir = _abs(raw_dir)
    files = sorted(glob.glob(str(raw_dir / "*.csv")))
    if not files:
        raise FileNotFoundError(f"No *.csv in {raw_dir}. See DATA_SOURCES.md.")
    frames = []
    for f in files:
        log.info("reading %s", f)
        df = pd.read_csv(f, low_memory=False, dtype=str, encoding="latin-1")
        df.columns = [c.strip() for c in df.columns]
        df = df[df["Label"] != "Label"]                       # repeated header rows
        ts = _parse_time(df["Timestamp"])
        ok = ts.notna()
        if (~ok).any():
            log.warning("%s: %d unparsable timestamps dropped", Path(f).name, int((~ok).sum()))
        df = df[ok].copy()
        df["timestamp"] = (ts[ok] - pd.Timestamp("1970-01-01")).dt.total_seconds()
        df["group"] = Path(f).stem
        df["attack_cat"] = df["Label"].str.strip().replace({"Benign": "Benign", "BENIGN": "Benign"})
        df["label"] = (df["attack_cat"] != "Benign").astype(int)
        feat = [c for c in df.columns if c not in CIC_ID_COLS + ["Timestamp", "Label", "timestamp",
                                                                   "group", "attack_cat", "label"]]
        for c in feat:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.drop(columns=[c for c in CIC_ID_COLS + ["Timestamp", "Label"] if c in df.columns])
        frames.append(_thin(df, max_rows_per_group, seed))
    out = pd.concat(frames, ignore_index=True, sort=False)
    return out


# --------------------------------------------------------------------------------------------
def load_synthetic(n_rows: int = 60000, n_features: int = 24, seed: int = 0, **_) -> pd.DataFrame:
    return make_synthetic(n_rows=n_rows, n_features=n_features, seed=seed)


def load_dataset(name: str, cfg: dict) -> pd.DataFrame:
    dcfg = cfg["datasets"][name]
    if name == "unsw":
        return load_unsw(dcfg["raw_dir"], dcfg.get("max_rows_per_group"), cfg.get("thin_seed", 0))
    if name == "cic":
        return load_cic(dcfg["raw_dir"], dcfg.get("max_rows_per_group"), cfg.get("thin_seed", 0))
    if name == "synthetic":
        return load_synthetic(dcfg.get("n_rows", 60000), dcfg.get("n_features", 24))
    raise ValueError(f"unknown dataset {name}")


def categorical_columns(name: str, df: pd.DataFrame) -> list[str]:
    if name == "unsw":
        return [c for c in UNSW_CATEGORICAL if c in df.columns]
    if name == "synthetic":
        return ["proto"]
    return []          # CIC-IDS2018 processed CSVs are fully numeric once identifiers are dropped


META_COLS = ["timestamp", "group", "attack_cat", "label"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


def _thin(df: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    """Uniform thinning per group, preserving chronological order (keeps the time distribution)."""
    if not max_rows:
        return df
    parts = []
    rng = np.random.default_rng(seed)
    for _, g in df.groupby("group", sort=False):
        if len(g) > max_rows:
            keep = np.sort(rng.choice(len(g), size=max_rows, replace=False))
            g = g.iloc[keep]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
