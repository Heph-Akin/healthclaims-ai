"""Raw DE-SynPUF claim files to one row per claim, and claims to one row per provider."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from . import config

FEATURES = ["claims", "patients", "claims_per_patient", "mean_payment", "median_payment",
            "p95_payment", "payment_per_patient", "mean_dx_codes", "mean_proc_codes",
            "duplicate_share", "top_dx_share", "zero_pay_share", "mean_days"]


def load_claims(path):
    """One row per claim. Segment 2 rows carry no dates or provider totals and are dropped."""
    head = pd.read_csv(path, nrows=0).columns
    dx = [c for c in head if c.startswith("ICD9_DGNS_CD")]
    proc = [c for c in head if c.startswith(("HCPCS_CD", "ICD9_PRCDR_CD"))]
    keep = ["DESYNPUF_ID", "CLM_ID", "SEGMENT", "CLM_FROM_DT", "CLM_THRU_DT", "PRVDR_NUM",
            "CLM_PMT_AMT"] + dx + proc
    parts = []
    for chunk in pd.read_csv(path, usecols=keep, dtype=str, chunksize=100_000):
        chunk = chunk[chunk["SEGMENT"] == "1"]
        parts.append(pd.DataFrame({
            "patient": chunk["DESYNPUF_ID"],
            "provider": chunk["PRVDR_NUM"],
            "start": pd.to_datetime(chunk["CLM_FROM_DT"], format="%Y%m%d", errors="coerce"),
            "end": pd.to_datetime(chunk["CLM_THRU_DT"], format="%Y%m%d", errors="coerce"),
            "payment": pd.to_numeric(chunk["CLM_PMT_AMT"], errors="coerce"),
            "dx_codes": chunk[dx].notna().sum(axis=1),
            "proc_codes": chunk[proc].notna().sum(axis=1),
            "top_dx": chunk[dx[0]],
        }))
    claims = pd.concat(parts, ignore_index=True)
    return claims.dropna(subset=["provider", "payment", "start"]).reset_index(drop=True)


def features(claims):
    """Provider profile. Uses only that provider's own claims."""
    c = claims.assign(
        days=(claims["end"] - claims["start"]).dt.days.fillna(0),
        zero=(claims["payment"] == 0).astype(float),
        dup=claims.duplicated(["provider", "patient", "start", "payment", "top_dx"], keep="first").astype(float),
    )
    g = c.groupby("provider", sort=True)
    out = g.agg(claims=("payment", "size"), patients=("patient", "nunique"),
                mean_payment=("payment", "mean"), median_payment=("payment", "median"),
                total=("payment", "sum"), mean_dx_codes=("dx_codes", "mean"),
                mean_proc_codes=("proc_codes", "mean"), duplicate_share=("dup", "mean"),
                zero_pay_share=("zero", "mean"), mean_days=("days", "mean"))
    out["p95_payment"] = g["payment"].quantile(0.95)
    out["claims_per_patient"] = out["claims"] / out["patients"]
    out["payment_per_patient"] = out["total"] / out["patients"]
    top = c.dropna(subset=["top_dx"]).groupby(["provider", "top_dx"]).size().groupby(level=0).max()
    out["top_dx_share"] = (top / out["claims"]).reindex(out.index).fillna(0.0)
    return out[FEATURES].astype(float)


def is_test(provider):
    """Stable split: the same provider number always lands on the same side."""
    digest = hashlib.sha256(f"{config.SEED}:{provider}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < config.TEST_SHARE


def split(table):
    mask = np.array([is_test(p) for p in table.index])
    return table[~mask], table[mask]
