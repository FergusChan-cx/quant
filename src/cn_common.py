"""Config / path / provenance helpers for the A-share (cn) baseline."""
from __future__ import annotations

import copy
import hashlib
import subprocess
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "cn" / "baseline_cn.yaml"
VENDOR_PYQLIB = Path("/mnt/storage/chenxi/quant/vendor/pyqlib")
DATA_TARBALL = PROJECT_ROOT / "data" / "cn" / "qlib_bin.tar.gz"


def load_config(path=None):
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def effective_config(cfg, stage, preprocess=None):
    """Resolve the stage overrides and the preprocessing arm.

    preprocess:
      "default" -> Alpha158 OWN defaults are used verbatim: no processor is passed at
                   all, so infer_processors=[] (nothing at all is fitted on features) and
                   learn_processors=[DropnaLabel, CSZScoreNorm(label)]. CSZScoreNorm is a
                   per-day cross-sectional z-score of the label: it shares no statistic
                   across time, hence it cannot leak future information.
      "robustz" -> sensitivity arm: explicit RobustZScoreNorm(feature, clip_outlier)
                   + Fillna + DropnaLabel + CSZScoreNorm(label), normaliser fitted on the
                   train segment only (fit window frozen to segments.train).
    """
    eff = copy.deepcopy(cfg)
    eff["stage"] = stage
    eff["preprocess"] = preprocess or cfg.get("preprocess", "default")
    assert eff["preprocess"] in ("default", "robustz"), "unknown preprocess arm: %s" % eff["preprocess"]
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


MLRUNS_URI = "file://" + str(PROJECT_ROOT / "mlruns")

def exp_manager_config(default_exp_name="cn_baseline"):
    """qlib 0.9.7 builds file:<abs path>, which mlflow>=3 reads as a *relative* path;
    pin a proper file:// URI (and mlflow>=3 needs MLFLOW_ALLOW_FILE_STORE=true)."""
    return {
        "class": "MLflowExpManager",
        "module_path": "qlib.workflow.expm",
        "kwargs": {"uri": MLRUNS_URI, "default_exp_name": default_exp_name},
    }


def init_qlib(eff):
    """Initialise qlib with both disk caches off: nothing is written outside the project."""
    import qlib
    from qlib.constant import REG_CN

    qlib.init(
        provider_uri=eff["qlib"]["provider_uri"],
        region=REG_CN,
        kernels=int(eff["qlib"]["kernels"]),
        expression_cache=None,
        dataset_cache=None,
        exp_manager=exp_manager_config(),
    )


def handler_config(eff):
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
    return PROJECT_ROOT / "data" / "cn" / "processed" / ("%s_%s" % (eff["preprocess"], eff["stage"]))


def results_root():
    return PROJECT_ROOT / "results" / "cn"


def run_id(stage, seed, tier, tag="", arm="default"):
    base = "cn_%s_%s" % (stage, arm)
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
    return _git(["rev-parse", "HEAD"], VENDOR_PYQLIB)


def data_sha256():
    """SHA256 of the source dataset archive (cached next to the archive)."""
    cache = DATA_TARBALL.parent / (DATA_TARBALL.name + ".sha256")
    if cache.exists():
        return cache.read_text().split()[0].strip()
    h = hashlib.sha256()
    with open(DATA_TARBALL, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    digest = h.hexdigest()
    cache.write_text(digest + "  " + DATA_TARBALL.name + "\n")
    return digest


def slice_segment(df, seg):
    idx = df.index.get_level_values("datetime")
    return df[(idx >= __import__("pandas").Timestamp(seg[0])) & (idx <= __import__("pandas").Timestamp(seg[1]))]
