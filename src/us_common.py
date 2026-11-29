"""Config / path / provenance helpers for the US (S&P 500) baseline (Step 1 Phase E).

This mirrors src/cn_common.py so that the already-validated A-share modules can be
reused without editing them: src/us_dataset.py rebinds cn_dataset's `C` handle to
this module, so cn_dataset.build()/load_cached()/audit_preprocess() run unchanged
with US paths, US region and the US handler.

Market-specific facts that live here (and nowhere else):
  * qlib region            REG_CN  -> REG_US
  * processed datasets     data/cn/processed -> data/us/processed/<arm>_<stage>_<market>
  * results                results/cn -> results/us
  * run ids                cn_* -> us_*
  * mlflow store           results/us/_mlruns (per-job override via US_MLRUNS)
  * annualisation          qlib's 238 sessions/yr -> 252 for the US, with the 238
                           numbers kept alongside for A-share comparability
  * data fingerprint       data/us/source/yahoo_csv_archive.tar.gz
  * future calendar        the US dump ships no calendars/day_future.txt (see
                           ensure_future_calendar)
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
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "us" / "baseline_us.yaml"
VENDOR_PYQLIB_US = Path("/mnt/storage/chenxi/quant/vendor/pyqlib_us")
VENDOR_PYQLIB_CN = Path("/mnt/storage/chenxi/quant/vendor/pyqlib")
DATA_TARBALL = PROJECT_ROOT / "data" / "us" / "source" / "yahoo_csv_archive.tar.gz"

US_SESSIONS = 252     # US trading days per year: the annualisation scaler used here
QLIB_SESSIONS = 238   # what qlib 0.9.7 risk_analysis uses by default (A-share convention)
EXP_NAME = ["us_baseline"]  # overridden per job by us_run --exp-name


def load_config(path=None):
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def effective_config(cfg, stage, preprocess=None, market=None):
    """Resolve stage overrides, the preprocessing arm and the universe."""
    eff = copy.deepcopy(cfg)
    eff["stage"] = stage
    eff["preprocess"] = preprocess or cfg.get("preprocess", "default")
    assert eff["preprocess"] in ("default", "robustz"), "unknown preprocess arm: %s" % eff["preprocess"]
    if market:
        eff["universe"]["market"] = market
    if stage == "smoke":
        ov = cfg["smoke"]
        eff["segments"] = copy.deepcopy(ov["segments"])
        eff["seeds"] = list(ov["seeds"])
        eff["cost_tiers"] = list(ov["cost_tiers"])
        eff["features"]["fit_start_time"] = ov["fit_start_time"]
        eff["features"]["fit_end_time"] = ov["fit_end_time"]
    elif stage == "full":
        eff["cost_tiers"] = list(cfg["costs"]["tiers"].keys())
    else:
        raise ValueError("unknown stage: %s" % stage)
    if eff["preprocess"] == "robustz":
        train = eff["segments"]["train"]
        win = (eff["features"]["fit_start_time"], eff["features"]["fit_end_time"])
        assert win == (train[0], train[1]), "fit window %s != train segment %s" % (win, train)
    return eff


def mlruns_root():
    return Path(os.environ.get("US_MLRUNS", str(PROJECT_ROOT / "results" / "us" / "_mlruns")))


def exp_manager_config(default_exp_name=None):
    """qlib 0.9.7 builds file:<abs path>, which mlflow>=3 reads as a *relative* path;
    pin a proper file:// URI (and mlflow>=3 needs MLFLOW_ALLOW_FILE_STORE=true).
    Kept inside results/us so the shared mlruns/ tree of the A-share runs is untouched."""
    default_exp_name = default_exp_name or EXP_NAME[0]
    uri = mlruns_root()
    uri.mkdir(parents=True, exist_ok=True)
    return {
        "class": "MLflowExpManager",
        "module_path": "qlib.workflow.expm",
        "kwargs": {"uri": "file://%s" % uri, "default_exp_name": default_exp_name},
    }


def ensure_future_calendar(eff, extra_days=5):
    """Give qlib the one trading day it needs BEYOND the last session of a segment.

    qlib's TradeCalendarManager.get_step_time() returns
    (calendar[start_index + step], epsilon_change(calendar[start_index + step + 1])), i.e. it
    reads one slot past the final trade day, and it loads that array from
    calendars/<freq>_future.txt. The A-share dump ships day_future.txt (to 2026-12-31); the US
    dump does not, so the last backtest step died with
    "IndexError: index 5492 is out of bounds for axis 0 with size 5492".

    Fix on the data side, not the config side: append the next few weekdays (Mon-Fri) to a new
    day_future.txt. Appending at the END leaves every existing day.txt index and every feature
    bin start_index untouched, and the spec segments (…-2026-10-30) stay verbatim. Idempotent.
    """
    cal_dir = Path(eff["qlib"]["provider_uri"]) / "calendars"
    day = cal_dir / "day.txt"
    fut = cal_dir / "day_future.txt"
    days = [l.strip() for l in day.read_text().splitlines() if l.strip()]
    if not days:
        return None
    last = pd.Timestamp(days[-1])
    tail = []
    cur = last
    while len(tail) < int(extra_days):
        cur = cur + pd.Timedelta(days=1)
        if cur.dayofweek < 5:  # Mon-Fri; US holidays are irrelevant for a lookahead slot
            tail.append(str(cur.date()))
    want = days + tail
    if fut.exists() and fut.read_text().splitlines() == want:
        return {"status": "present", "last_day": days[-1], "future_tail": tail}
    fut.write_text(chr(10).join(want) + chr(10))
    return {"status": "written", "last_day": days[-1], "future_tail": tail}


def init_qlib(eff):
    """qlib.init for the US: REG_US, both disk caches off, mlflow store under results/us."""
    ensure_future_calendar(eff)
    import qlib
    from qlib.constant import REG_US

    qlib.init(
        provider_uri=eff["qlib"]["provider_uri"],
        region=REG_US,
        kernels=int(eff["qlib"]["kernels"]),
        expression_cache=None,
        dataset_cache=None,
        exp_manager=exp_manager_config(),
    )


def handler_config(eff):
    """Handler config for qlib.utils.init_instance_by_config (UsAlpha158, see us_handler)."""
    kw = {
        "instruments": eff["universe"]["market"],
        "start_time": eff["segments"]["train"][0],
        "end_time": eff["segments"]["test"][1],
        "label": ([eff["label"]["expr"]], [eff["label"]["name"]]),
    }
    if eff["preprocess"] == "robustz":
        kw["fit_start_time"] = eff["features"]["fit_start_time"]
        kw["fit_end_time"] = eff["features"]["fit_end_time"]
        kw["infer_processors"] = copy.deepcopy(eff["features"]["infer_processors"])
        kw["learn_processors"] = copy.deepcopy(eff["features"]["learn_processors"])
    return {"class": eff["features"]["class"], "module_path": eff["features"]["module_path"], "kwargs": kw}


def processed_dir(eff):
    """data/us/processed/<arm>_<stage>_<market> — the universe is part of the key because
    the E4 sensitivity arm is a different instrument set, hence a different dataset."""
    return (PROJECT_ROOT / "data" / "us" / "processed"
            / ("%s_%s_%s" % (eff["preprocess"], eff["stage"], eff["universe"]["market"])))


def results_root():
    return PROJECT_ROOT / "results" / "us"


def run_id(stage, seed, tier, tag="", arm="default"):
    base = "us_%s_%s" % (stage, arm)
    if tag:
        base += "_" + tag
    return "%s_s%d_%s" % (base, int(seed), tier)


def _git(args, cwd):
    try:
        return subprocess.check_output(["git", "-C", str(cwd)] + args, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unavailable"


def project_commit():
    return _git(["rev-parse", "HEAD"], PROJECT_ROOT)


def pyqlib_commit():
    for p in (VENDOR_PYQLIB_US, VENDOR_PYQLIB_CN):
        if Path(p).exists():
            return _git(["rev-parse", "HEAD"], p)
    return "unavailable"


def qlib_version():
    import qlib

    return getattr(qlib, "__version__", "unknown")


def data_sha256():
    """SHA256 of the raw US price archive (cached next to the archive)."""
    if not DATA_TARBALL.exists():
        return "unavailable"
    cache = DATA_TARBALL.parent / (DATA_TARBALL.name + ".sha256")
    if cache.exists():
        return cache.read_text().split()[0].strip()
    h = hashlib.sha256()
    with open(DATA_TARBALL, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    digest = h.hexdigest()
    cache.write_text(digest + "  " + DATA_TARBALL.name + chr(10))
    return digest


def slice_segment(df, seg):
    idx = df.index.get_level_values("datetime")
    return df[(idx >= pd.Timestamp(seg[0])) & (idx <= pd.Timestamp(seg[1]))]


def risk_us(returns):
    """qlib risk_analysis equivalent with N=252 (US sessions/yr).

    Same "sum" accumulation convention as qlib.contrib.evaluate.risk_analysis:
    annualized_return = mean*N, information_ratio = mean/std(ddof=1)*sqrt(N),
    max_drawdown on the summed curve. The N=238 numbers qlib would have produced are
    kept alongside so the US numbers stay directly comparable with results/cn/.
    """
    s = pd.Series(returns, dtype=float)
    if len(s) < 2:
        return {}
    mean, std = float(s.mean()), float(s.std(ddof=1))
    ann = (mean / std * np.sqrt(US_SESSIONS)) if std > 0 else 0.0
    ann238 = (mean / std * np.sqrt(QLIB_SESSIONS)) if std > 0 else 0.0
    return {
        "mean": mean,
        "std": std,
        "annualized_return": mean * US_SESSIONS,
        "information_ratio": ann,
        "max_drawdown": float((s.cumsum() - s.cumsum().cummax()).min()),
        "annualized_return_N238_qlib_default": mean * QLIB_SESSIONS,
        "information_ratio_N238_qlib_default": ann238,
        "n_sessions_per_year": US_SESSIONS,
    }


def instruments_path(market):
    return PROJECT_ROOT / "data" / "us" / "qlib_bin" / "instruments" / ("%s.txt" % market)
