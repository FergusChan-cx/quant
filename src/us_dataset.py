"""US dataset build: cn_dataset, driven through us_common instead of cn_common.

`cn_dataset` resolves every path/qlib/handler decision through its module-level handle
`C`; rebinding that handle is enough to run the whole verified A-share dataset code
(fit-window audit, preprocessing audit, parquet cache) on the US data. No cn_*.py file
is edited.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cn_dataset as _DS
import us_common as C

_DS.C = C  # <- the whole bypass: cn_dataset now sees US paths, REG_US and the US handler

build = _DS.build
ensure_dataset = _DS.ensure_dataset
load_cached = _DS.load_cached
load_cache_frames = _DS.load_cache_frames
prepare_segments = _DS.prepare_segments
audit_preprocess = _DS.audit_preprocess
fit_window_hits = _DS.fit_window_hits


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--market", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    eff = C.effective_config(C.load_config(a.config), a.stage, market=a.market)
    meta = ensure_dataset(eff, force=a.force)
    print(json.dumps({k: meta.get(k) for k in ("stage", "preprocess", "n_rows", "n_features",
                                               "n_instruments", "dates", "build_seconds")}, indent=2))
