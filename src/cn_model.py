"""Train / predict with qlib's LGBModel on cached (parquet) frames."""
from __future__ import annotations

import numpy as np
import pandas as pd
from qlib.utils import init_instance_by_config


class FrameDataset:
    """Minimal stand-in for DatasetH over in-memory frames with (feature, label) columns."""

    def __init__(self, frames):
        self.frames = frames
        self.segments = list(frames.keys())

    def prepare(self, segments, col_set=None, data_key=None, **kwargs):
        if isinstance(segments, str):
            df = self.frames[segments]
        else:
            df = pd.concat([self.frames[s] for s in segments])
        if col_set is None:
            return df
        if isinstance(col_set, str):
            col_set = [col_set]
        return df[col_set]


def shuffle_label_within_date(df, seed):
    """Permute the label across instruments inside every date (destroys the signal)."""
    out = df.copy()
    key = out.index.get_level_values("datetime")
    codes, _ = pd.factorize(key)
    labels = out["label"].values.copy()
    rng = np.random.default_rng(seed)
    new = labels.copy()
    for code in range(int(codes.max()) + 1):
        rows = np.flatnonzero(codes == code)
        if len(rows) < 2:
            continue
        new[rows] = labels[rng.permutation(rows)]
    out["label"] = new
    return out


def train_and_predict(eff, seed, frames, shuffle_label=False, shuffle_seed=None):
    conf = {"class": eff["model"]["class"], "module_path": eff["model"]["module_path"],
            "kwargs": dict(eff["model"]["kwargs"], seed=int(seed))}
    model = init_instance_by_config(conf)
    train = frames["train"]
    valid = frames["valid"]
    if shuffle_label:
        s = int(seed if shuffle_seed is None else shuffle_seed)
        train = shuffle_label_within_date(train, s)
        valid = shuffle_label_within_date(valid, s + 1000)
    model.fit(FrameDataset({"train": train, "valid": valid}))
    pred = model.predict(FrameDataset({"test": frames["test"]}), segment="test")
    info = {
        "seed": int(seed),
        "shuffle_label": bool(shuffle_label),
        "best_iteration": int(getattr(model.model, "best_iteration", 0) or 0),
        "n_train_rows": int(len(train)),
        "n_valid_rows": int(len(valid)),
        "n_test_rows": int(len(frames["test"])),
    }
    return model, pred, info
