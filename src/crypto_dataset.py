"""Crypto dataset build: cn_dataset, driven through crypto_common.

Same bypass as src/us_dataset.py: rebind cn_dataset's module handle `C` so the verified
A-share dataset code (fit-window audit, preprocess audit, parquet cache) runs on crypto
paths. The only addition is the monthly-universe mask, applied to the cached frames
(qlib instruments are static [start,end] rows and cannot express a monthly membership).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cn_dataset as _DS
import crypto_common as C

_DS.C = C

build = _DS.build
ensure_dataset = _DS.ensure_dataset
load_cached = _DS.load_cached
audit_preprocess = _DS.audit_preprocess
fit_window_hits = _DS.fit_window_hits


def load_pool_masked(eff):
    """Cached frames restricted to the monthly pool of this arm."""
    frame, raw_label = load_cached(eff)
    n0 = len(frame)
    frame = C.mask_to_pool(frame, eff)
    raw_label = C.mask_to_pool(raw_label, eff)
    print("[dataset] monthly-pool mask: %d -> %d rows (%.1f%% kept, %d instruments)"
          % (n0, len(frame), 100.0 * len(frame) / max(n0, 1),
             frame.index.get_level_values("instrument").nunique()), flush=True)
    return frame, raw_label


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--arm", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    eff = C.effective_config(C.load_config(a.config), a.stage, arm=a.arm)
    meta = ensure_dataset(eff, force=a.force)
    print(json.dumps({k: meta.get(k) for k in ("stage", "preprocess", "n_rows", "n_features",
                                               "n_instruments", "dates", "build_seconds")},
                     indent=2))
