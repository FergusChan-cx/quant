"""Config / path / provenance helpers for the crypto baseline (Step 1 Phase G).

Mirrors src/us_common.py: src/cn_dataset.py resolves every path, qlib and handler decision
through its module-level handle `C`, so src/crypto_dataset.py rebinds that handle to this
module and the already-validated A-share dataset code (fit audit, preprocess audit, parquet
cache) runs unchanged on the crypto data. No cn_*.py / us_*.py file is edited.

Market-specific facts that live here (and nowhere else):
  * annualisation        365 sessions/year (24/7 market) - qlib's 238 kept alongside
  * processed datasets   data/crypto/processed/<arm>_<stage>
  * results              results/crypto, run ids crypto_<stage>_<arm>_s<seed>_<tier>
  * universe             monthly dynamic top-100, two arms (clean / levkept)
  * benchmark            equal-weight pool index built by src/crypto_segments.py bench
"""
from __future__ import annotations

import copy
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "crypto" / "baseline_crypto.yaml"
VENDOR_PYQLIB_CRYPTO = Path("/mnt/storage/chenxi/quant/vendor/pyqlib_crypto")
META = PROJECT_ROOT / "data" / "crypto" / "meta"
SHA_MANIFEST = META / "raw_sha256.txt"

CRYPTO_SESSIONS = 365   # 24/7 market: every calendar day is a session
QLIB_SESSIONS = 238     # qlib 0.9.7 risk_analysis default (A-share convention)
EXP_NAME = ["crypto_baseline"]


def load_config(path=None):
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def effective_config(cfg, stage, arm=None, preprocess=None):
    eff = copy.deepcopy(cfg)
    eff["stage"] = stage
    eff["preprocess"] = preprocess or cfg.get("preprocess", "default")
    assert eff["preprocess"] == "default", "only the main (Alpha158 default) arm is in scope"
    arm = arm or cfg["universe"]["arm"]
    assert arm in cfg["universe"]["arms"], "unknown universe arm: %s" % arm
    eff["arm"] = arm
    eff["universe"].update(cfg["universe"]["arms"][arm])
    eff["universe"]["arm"] = arm
    eff["backtest"]["benchmark"] = cfg["backtest"]["benchmarks"][arm]
    if stage == "smoke":
        ov = cfg["smoke"]
        import copy as _copy
        eff["seeds"] = list(ov["seeds"])
        eff["cost_tiers"] = list(ov["cost_tiers"])
        eff["segments"] = _copy.deepcopy(ov["segments"])
    elif stage == "full":
        eff["cost_tiers"] = list(cfg["costs"]["tiers"].keys())
    else:
        raise ValueError("unknown stage: %s" % stage)
    return eff


def mlruns_root():
    return Path(os.environ.get("CRYPTO_MLRUNS",
                               str(PROJECT_ROOT / "results" / "crypto" / "_mlruns")))


def exp_manager_config(default_exp_name=None):
    """mlflow>=3 refuses the file store unless MLFLOW_ALLOW_FILE_STORE=true, and qlib hands
    mlflow a bare path that it reads as relative; pin a file:// URI under results/crypto so
    the shared mlruns trees of the CN/US runs stay untouched."""
    default_exp_name = default_exp_name or EXP_NAME[0]
    uri = mlruns_root()
    uri.mkdir(parents=True, exist_ok=True)
    return {"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": "file://%s" % uri, "default_exp_name": default_exp_name}}


def ensure_future_calendar(eff, extra_days=5):
    """Give qlib the one session it needs BEYOND the last day of a segment.

    qlib's TradeCalendarManager.get_step_time() reads calendar[start + step + 1], i.e. one
    slot past the final trade day, from calendars/<freq>_future.txt. Only day.txt is dumped,
    so the last backtest step dies with "IndexError: index 3364 is out of bounds for axis 0
    with size 3364". Same fix as src/us_common.py: write day_future.txt = the full existing
    calendar + a short tail, APPEND-ONLY, so every existing day.txt index and every feature
    bin start_index stays untouched. Crypto trades every calendar day, so the tail is plain
    consecutive dates (no weekday/holiday skipping). Idempotent.
    """
    cal_dir = Path(eff["qlib"]["provider_uri"]) / "calendars"
    day, fut = cal_dir / "day.txt", cal_dir / "day_future.txt"
    days = [l.strip() for l in day.read_text().splitlines() if l.strip()]
    if not days:
        return None
    tail = [(pd.Timestamp(days[-1]) + pd.Timedelta(days=k)).date().isoformat()
            for k in range(1, int(extra_days) + 1)]
    want = days + tail
    if fut.exists() and fut.read_text().splitlines() == want:
        return {"status": "present", "last_day": days[-1], "tail": tail}
    fut.write_text(chr(10).join(want) + chr(10))
    return {"status": "written", "last_day": days[-1], "tail": tail}


def init_qlib(eff):
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import qlib
    from qlib.constant import REG_US

    uri = Path(eff["qlib"]["provider_uri"])
    (uri / "calendars").mkdir(parents=True, exist_ok=True)
    fut = ensure_future_calendar(eff)
    print("[qlib] future calendar: %s" % (fut,), flush=True)
    qlib.init(provider_uri=str(uri), region=REG_US, kernels=int(eff["qlib"]["kernels"]),
              expression_cache=None, dataset_cache=None, exp_manager=exp_manager_config())


def handler_config(eff):
    """Alpha158 over the arm's ever-pooled instrument list; the monthly mask is applied to
    the cached frames in crypto_dataset.load_pool_masked (qlib instruments are static
    [start,end] rows, they cannot express a monthly membership)."""
    return {
        "class": eff["features"]["class"],
        "module_path": eff["features"]["module_path"],
        "kwargs": {
            "instruments": eff["universe"]["instruments"],
            "start_time": eff["segments"]["train"][0],
            "end_time": eff["segments"]["test"][1],
            "label": ([eff["label"]["expr"]], [eff["label"]["name"]]),
        },
    }


def processed_dir(eff):
    return (PROJECT_ROOT / "data" / "crypto" / "processed"
            / ("%s_%s" % (eff["arm"], eff["stage"])))


def results_root():
    return PROJECT_ROOT / "results" / "crypto"


def run_id(stage, seed, tier, arm, tag=""):
    base = "crypto_%s_%s" % (stage, arm)
    if tag:
        base += "_" + tag
    return "%s_s%d_%s" % (base, int(seed), tier)


def _git(args, cwd):
    try:
        return subprocess.check_output(["git", "-C", str(cwd)] + args,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unavailable"


def project_commit():
    return _git(["rev-parse", "HEAD"], PROJECT_ROOT)


def pyqlib_commit():
    return _git(["rev-parse", "HEAD"], VENDOR_PYQLIB_CRYPTO)


def qlib_version():
    import qlib

    return getattr(qlib, "__version__", "unknown")


def data_sha256():
    """SHA256 of the Phase-D archive manifest (29k lines, covers every raw zip digest)."""
    if not SHA_MANIFEST.exists():
        return "unavailable"
    return hashlib.sha256(SHA_MANIFEST.read_bytes()).hexdigest()


def slice_segment(df, seg):
    idx = df.index.get_level_values("datetime")
    return df[(idx >= pd.Timestamp(seg[0])) & (idx <= pd.Timestamp(seg[1]))]


def risk_crypto(returns):
    """qlib risk_analysis formula with N=365 (this market trades every calendar day)."""
    s = pd.Series(returns, dtype=float)
    if len(s) < 2:
        return {}
    mean, std = float(s.mean()), float(s.std(ddof=1))
    return {
        "mean": mean,
        "std": std,
        "annualized_return": mean * CRYPTO_SESSIONS,
        "information_ratio": (mean / std * np.sqrt(CRYPTO_SESSIONS)) if std > 0 else 0.0,
        "max_drawdown": float((s.cumsum() - s.cumsum().cummax()).min()),
        "annualized_return_N238_qlib_default": mean * QLIB_SESSIONS,
        "information_ratio_N238_qlib_default":
            (mean / std * np.sqrt(QLIB_SESSIONS)) if std > 0 else 0.0,
        "n_sessions_per_year": CRYPTO_SESSIONS,
    }


def universe_map(eff):
    """{(month, seg_symbol): 1} for the pooled rows of this arm."""
    f = PROJECT_ROOT / eff["universe"]["file"]
    u = pd.read_csv(f)
    p = u[u["in_universe"] == 1]
    # qlib instrument codes are upper-case (fname_to_code), the universe file keeps the
    # csv file stem ('LUNAUSDT_v2'); normalise to upper so the mask cannot miss rows.
    return set(zip(p["month"], p["symbol"].str.upper()))


def mask_to_pool(df, eff):
    """Keep only rows whose (month, instrument) is in the monthly pool of this arm."""
    keys = universe_map(eff)
    dt = df.index.get_level_values("datetime")
    inst = df.index.get_level_values("instrument")
    months = pd.PeriodIndex(dt, freq="M").astype(str)
    codes = pd.Index(inst).str.upper()
    keep = np.fromiter(((m, i) in keys for m, i in zip(months, codes)), dtype=bool, count=len(df))
    out = df[keep]
    return out


def benchmark_series(eff):
    """Daily equal-weight pool return (realised close(t-1)->close(t)), built by
    src/crypto_segments.py bench over exactly this arm's monthly pool."""
    rel = eff["backtest"]["benchmark_files"][eff["arm"]]
    df = pd.read_csv(PROJECT_ROOT / rel, parse_dates=["date"]).set_index("date")
    lvl = df["eqpool_level"].astype(float)
    return lvl.pct_change().dropna()