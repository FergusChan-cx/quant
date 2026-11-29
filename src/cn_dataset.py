"""Build the Alpha158 dataset once, audit the fit window, cache frames to parquet."""
from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

import cn_common as C

CACHE_FORMAT_VERSION = 2
CACHE_FRAMES = ('features', 'label_train', 'label_raw')


def fit_window_hits(handler):
    hits = []
    for attr in ("infer_processors", "learn_processors", "shared_processors"):
        for proc in getattr(handler, attr):
            if hasattr(proc, "fit_start_time") and hasattr(proc, "fit_end_time"):
                hits.append(
                    (
                        attr,
                        type(proc).__name__,
                        str(pd.Timestamp(proc.fit_start_time).date()),
                        str(pd.Timestamp(proc.fit_end_time).date()),
                    )
                )
    return hits


def _audit_robustz(handler, eff):
    """Print and assert the real fit window of every fitted processor."""
    fs, fe = eff["features"]["fit_start_time"], eff["features"]["fit_end_time"]
    hits = fit_window_hits(handler)
    print("[fit-audit] FIT WINDOW (config, frozen to train segment) = %s ~ %s" % (fs, fe), flush=True)
    print("[fit-audit] processors owning a fit window: %s" % (hits,), flush=True)
    assert hits, "no fitted processor found: standardisation would not be train-only"
    for attr, name, pfs, pfe in hits:
        assert (pfs, pfe) == (fs, fe), "processor %s fit window %s~%s != declared %s~%s" % (name, pfs, pfe, fs, fe)

    # exact proof: the fitted statistics must equal the median/MAD recomputed on the
    # TRAIN rows only, and must differ from the median over the whole sample.
    raw = handler.fetch(col_set="feature", data_key=DataHandlerLP.DK_R)
    dates = raw.index.get_level_values("datetime")
    in_fit = (dates >= pd.Timestamp(fs)) & (dates <= pd.Timestamp(fe))
    raw_fit, raw_all = raw[in_fit].values, raw.values
    fitted = [p for attr in ("infer_processors", "learn_processors") for p in getattr(handler, attr)
              if hasattr(p, "mean_train")]
    assert fitted, "no median-based normaliser found to audit"
    proof = []
    for proc in fitted:
        my_med = np.nanmedian(raw_fit, axis=0)
        my_mad = np.nanmean(np.abs(raw_fit - my_med), axis=0)
        d_train = float(np.nanmax(np.abs(my_med - proc.mean_train)))
        d_all = float(np.nanmax(np.abs(np.nanmedian(raw_all, axis=0) - proc.mean_train)))
        print("[fit-audit] %s: max|fitted_stat - median(train rows only)| = %.3e ; "
              "max|fitted_stat - median(all rows)| = %.6f ; MAD(train) mean = %.4f"
              % (type(proc).__name__, d_train, d_all, float(np.nanmean(my_mad))), flush=True)
        assert d_train < 1e-8, "fitted statistics do not match the train rows -> fit window violated"
        proof.append({"processor": type(proc).__name__, "max_abs_diff_vs_train_median": d_train,
                      "max_abs_diff_vs_full_sample_median": d_all,
                      "mad_mean_train": float(np.nanmean(my_mad))})

    feat = handler.fetch(col_set="feature", data_key=DataHandlerLP.DK_L)
    fdates = feat.index.get_level_values("datetime")
    fin = (fdates >= pd.Timestamp(fs)) & (fdates <= pd.Timestamp(fe))
    tr, te = feat[fin], feat[~fin]
    med_tr, med_te = tr.median(), te.median()
    mad_tr = (tr - med_tr).abs().mean()
    print("[fit-audit] standardised fit-slice mean|median|=%.5f max|median|=%.5f MAD(mean)=%.4f "
          "(non-zero residuals are the clip_outlier(+-3) tail clamp)"
          % (float(med_tr.abs().mean()), float(med_tr.abs().max()), float(mad_tr.mean())), flush=True)
    print("[fit-audit] standardised out-of-fit mean|median|=%.5f max|median|=%.5f"
          % (float(med_te.abs().mean()), float(med_te.abs().max())), flush=True)
    assert float(med_tr.abs().mean()) < 0.01, "standardised train slice is not centred: fit window violated"
    assert float(med_te.abs().mean()) > 5 * float(med_tr.abs().mean()), "in/out-of-fit centring indistinguishable"
    return {"fit_start_time": fs, "fit_end_time": fe, "processors": hits, "exact_train_proof": proof,
            "fit_slice_mean_abs_median": float(med_tr.abs().mean()),
            "fit_slice_mad_mean": float(mad_tr.mean()),
            "out_of_fit_mean_abs_median": float(med_te.abs().mean())}


def audit_preprocess(handler, eff):
    """Print the ACTUAL processors and prove what is (and is not) fitted on features."""
    arm = eff["preprocess"]
    infer = [type(p).__name__ for p in handler.infer_processors]
    learn = [type(p).__name__ for p in handler.learn_processors]
    print("[preprocess] arm=%s" % arm, flush=True)
    print("[preprocess] ACTUAL infer_processors=%s learn_processors=%s" % (infer, learn), flush=True)

    if arm == "default":
        assert infer == [], "default arm must carry no feature processor, got %s" % (infer,)
        assert learn == ["DropnaLabel", "CSZScoreNorm"], "unexpected Alpha158 defaults: %s" % (learn,)
        fitted = [type(p).__name__ for attr in ("infer_processors", "learn_processors", "shared_processors")
                  for p in getattr(handler, attr) if hasattr(p, "fit_start_time")]
        print("[preprocess] processors holding a fit window: %s (empty = nothing fitted on features)"
              % (fitted,), flush=True)
        assert fitted == [], "default arm unexpectedly fits a processor: %s" % (fitted,)

        raw = handler.fetch(col_set="label", data_key=DataHandlerLP.DK_R)["LABEL0"]
        proc = handler.fetch(col_set="label", data_key=DataHandlerLP.DK_L)["LABEL0"]
        common_idx = raw.index.intersection(proc.index)
        r = raw.loc[common_idx]
        byday = r.groupby(level="datetime")
        diffs = {}
        for ddof in (0, 1):
            z = (r - byday.transform("mean")) / byday.transform("std", ddof=ddof)
            diffs[ddof] = float((z - proc.loc[common_idx]).abs().max())
            print("[preprocess] CSZScoreNorm rebuilt from the raw label with that day own mean/std(ddof=%d): max_abs_diff=%.3e" % (ddof, diffs[ddof]), flush=True)
        assert min(diffs.values()) < 1e-4, "CSZScoreNorm is not a per-day cross-sectional z-score"
        dm = proc.groupby(level="datetime").mean().abs().mean()
        ds = proc.groupby(level="datetime").std(ddof=1).mean()
        print("[preprocess] standardised label per-day |mean|=%.3e per-day std=%.4f "
              "(each day uses only its own cross-section; no cross-time statistic)"
              % (float(dm), float(ds)), flush=True)
        assert float(dm) < 1e-6 and abs(float(ds) - 1.0) < 1e-3
        return {"arm": arm, "infer_processors": infer, "learn_processors": learn,
                "fit_start_time": None, "fit_end_time": None, "processors": [],
                "fitted_processors_with_fit_window": fitted,
                "cszscore_rebuild_max_abs_diff": diffs,
                "daily_mean_abs": float(dm), "daily_std": float(ds)}

    out = _audit_robustz(handler, eff)
    out["arm"] = arm
    out["infer_processors"] = infer
    out["learn_processors"] = learn
    return out


@contextmanager
def cache_lock(out_dir, mode):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".cache.lock").open("a") as handle:
        fcntl.flock(handle, mode)
        yield


def read_cache_meta(out_dir):
    marker = out_dir / "meta.json"
    if not marker.is_file():
        return None
    try:
        meta = json.loads(marker.read_text())
    except json.JSONDecodeError:
        return None
    if meta.get("cache_format_version") != CACHE_FORMAT_VERSION:
        return None
    if not all((out_dir / (name + ".parquet")).is_file() for name in CACHE_FRAMES):
        return None
    return meta


def build(eff, force=False):
    # The caller also uses this provider for the trading calendar and the backtest.
    C.init_qlib(eff)
    out_dir = C.processed_dir(eff)
    with cache_lock(out_dir, fcntl.LOCK_EX):
        meta = None if force else read_cache_meta(out_dir)
        if meta is not None:
            print("[build] cached dataset found: %s" % out_dir, flush=True)
            return meta
        return build_cache(eff, out_dir)


def build_cache(eff, out_dir):
    conf = C.handler_config(eff)
    print("[build] handler config: %s" % json.dumps(conf, default=str), flush=True)
    t0 = time.time()
    handler = init_instance_by_config(conf)
    handler.setup_data()
    build_s = time.time() - t0
    print("[build] handler.setup_data() took %.1fs" % build_s, flush=True)
    audit = audit_preprocess(handler, eff)

    dk_l = handler.fetch(col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    dk_i = handler.fetch(col_set="feature", data_key=DataHandlerLP.DK_I)
    dk_r = handler.fetch(col_set="label", data_key=DataHandlerLP.DK_R)
    common = dk_l.index.intersection(dk_i.index)
    assert np.allclose(dk_l["feature"].loc[common].values, dk_i.loc[common].values, equal_nan=True), (
        "learn/infer feature blocks differ")
    print("[build] DK_L and DK_I feature blocks identical on %d common rows "
          "(DK_L additionally drops %d NaN-label rows)" % (len(common), len(dk_i) - len(dk_l)), flush=True)
    assert list(dk_r.columns) == ["LABEL0"], "unexpected raw label columns: %s" % list(dk_r.columns)

    out_dir.mkdir(parents=True, exist_ok=True)
    if not dk_l.index.isin(dk_i.index).all():
        raise ValueError("Learn rows missing in inference frame")
    feat = dk_i.astype("float32")
    label_train = dk_l["label"].astype("float32")
    label_raw = dk_r.astype("float32")
    marker = out_dir / "meta.json"
    marker.unlink(missing_ok=True)
    for name, obj in zip(CACHE_FRAMES, (feat, label_train, label_raw)):
        assert obj.index.names == ["datetime", "instrument"], "unexpected index names: %s" % (obj.index.names,)
        obj.to_parquet(out_dir / (name + ".parquet"))
    feat0 = feat.columns.get_level_values(-1) if isinstance(feat.columns, pd.MultiIndex) else feat.columns
    meta = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "stage": eff["stage"],
        "preprocess": eff["preprocess"],
        "segments": eff["segments"],
        "handler": {k: v for k, v in conf.items() if k != "kwargs"},
        "handler_kwargs": {k: v for k, v in conf["kwargs"].items() if k != "learn_processors"},
        "fit_audit": audit,
        "n_features": int(len(feat0)),
        "n_rows": int(len(feat)),
        "dates": [str(pd.Timestamp(feat.index.get_level_values("datetime").min()).date()),
                  str(pd.Timestamp(feat.index.get_level_values("datetime").max()).date())],
        "n_instruments": int(feat.index.get_level_values("instrument").nunique()),
        "label_train_nan": int(label_train.isna().sum().sum()),
        "label_raw_nan": int(label_raw.isna().sum().sum()),
        "build_seconds": round(build_s, 1),
        "project_commit": C.project_commit(),
        "pyqlib_commit": C.pyqlib_commit(),
        "data_sha256": C.data_sha256(),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    marker.write_text(json.dumps(meta, indent=2, default=str))
    print("[build] dataset written to %s (%d rows x %d features)" % (out_dir, len(feat), int(len(feat0))), flush=True)
    return meta


def ensure_dataset(eff, force=False):
    return build(eff, force=force)


def load_cache_frames(eff):
    """Load inference features, learn labels, and raw evaluation labels."""
    out_dir = C.processed_dir(eff)
    with cache_lock(out_dir, fcntl.LOCK_SH):
        if read_cache_meta(out_dir) is None:
            raise RuntimeError("Dataset cache is incomplete or outdated. Run the dataset build again.")
        features, label_train, label_raw = (
            pd.read_parquet(out_dir / (name + ".parquet")) for name in CACHE_FRAMES
        )
    return features, label_train, label_raw


def prepare_segments(eff, features, label_train):
    from qlib.data.data import D, ExpressionD

    # Use the same right-hand expression window that Qlib uses to load prices.
    label = ExpressionD.get_expression_instance(eff["label"]["expr"])
    _, lookahead = label.get_extended_window_size()
    calendar = pd.DatetimeIndex(D.calendar(freq="day"))
    label_segments = {}
    for name, (start, end) in eff["segments"].items():
        sessions = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
        if len(sessions) <= lookahead:
            raise ValueError("The %s segment has no sessions with an in-segment label" % name)
        label_segments[name] = [start, sessions[-1 - lookahead].date().isoformat()]

    frames = {}
    for name in ("train", "valid"):
        labels = C.slice_segment(label_train, label_segments[name]).dropna()
        if labels.empty:
            raise ValueError("The %s segment has no usable labels after the boundary check" % name)
        frames[name] = pd.concat({"feature": features.loc[labels.index], "label": labels}, axis=1)
    frames["test"] = pd.concat({"feature": C.slice_segment(features, eff["segments"]["test"])}, axis=1)
    return frames, label_segments, lookahead


def load_cached(eff):
    """Compatibility for audit scripts that expect rows with processed labels."""
    feat, label_train, label_raw = load_cache_frames(eff)
    frame = pd.concat({"feature": feat.loc[label_train.index], "label": label_train}, axis=1)
    return frame, label_raw


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    eff = C.effective_config(C.load_config(a.config), a.stage)
    meta = ensure_dataset(eff, force=a.force)
    print(json.dumps(meta.get("fit_audit", {}), indent=2, default=str))
    sys.exit(0)
