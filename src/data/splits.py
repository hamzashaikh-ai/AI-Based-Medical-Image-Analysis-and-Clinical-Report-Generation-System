"""Patient-disjoint train / validation / test splits (Week 03).

All studies that share a patient (proxy) ID go to the same split, so no patient is ever seen in
training and test. The split is stratified on a coarse label (the rarest finding a study has, else
"other_abnormal", else "normal") so every split keeps a similar mix, and it is fixed by a seed.
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
SPLIT_ORDER = ("train", "val", "test")


def priority_label(df: pd.DataFrame, tag_cols, normal_col: str = "tag_normal") -> pd.Series:
    """One label per study: its rarest finding, else 'other_abnormal', else 'normal'."""
    counts = df[list(tag_cols)].sum().sort_values()                 # rarest first
    finding_cols = [c for c in counts.index if c != normal_col]
    labels = np.full(len(df), "other_abnormal", dtype=object)
    if normal_col in df.columns:
        labels[df[normal_col].to_numpy(bool)] = "normal"
    for c in reversed(finding_cols):                                # the rarest finding is written last, so it wins
        labels[df[c].to_numpy(bool)] = c.replace("tag_", "")
    return pd.Series(labels, index=df.index, name="strat_label")


def make_splits(df: pd.DataFrame, y, group_col: str = "patient_proxy", fractions: dict | None = None,
                n_splits: int = 10, seed: int = 42) -> pd.Series:
    """Assign every row to train / val / test without splitting a patient group.

    The data is cut into `n_splits` stratified group folds and whole folds are handed to the splits,
    so fractions must be multiples of 1 / n_splits (0.7 / 0.1 / 0.2 with 10 folds).
    """
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    per_fold = 1.0 / n_splits
    n_folds = {k: int(round(v / per_fold)) for k, v in fractions.items()}
    if sum(n_folds.values()) != n_splits or any(abs(n_folds[k] * per_fold - fractions[k]) > 1e-9 for k in fractions):
        raise ValueError(f"fractions {fractions} must be multiples of 1/{n_splits} and add up to 1")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # the rarest class may be small
        for i, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), np.asarray(y), groups=df[group_col].to_numpy())):
            fold[idx] = i
    assert (fold >= 0).all()

    fold_to_split, cursor = {}, 0
    for name in ("test", "val", "train"):                            # fixed order, so the result depends only on the seed
        for _ in range(n_folds.get(name, 0)):
            fold_to_split[cursor] = name
            cursor += 1
    return pd.Series([fold_to_split[f] for f in fold], index=df.index, name="split")


def overlap_report(df: pd.DataFrame, split_col: str = "split", keys=("patient_proxy", "study_id", "image_id")) -> pd.DataFrame:
    """How many IDs each pair of splits shares. Every number must be 0."""
    present = [s for s in SPLIT_ORDER if s in set(df[split_col])]
    rows = []
    for key in keys:
        for a, b in combinations(present, 2):
            shared = set(df.loc[df[split_col] == a, key]) & set(df.loc[df[split_col] == b, key])
            rows.append({"id": key, "split_a": a, "split_b": b, "shared": len(shared)})
    return pd.DataFrame(rows)


def split_summary(df: pd.DataFrame, split_col: str, tag_cols, text_cols=("has_findings",)) -> pd.DataFrame:
    """Size and content of each split, so imbalances are visible."""
    rows = []
    for s in [x for x in SPLIT_ORDER if x in set(df[split_col])]:
        d = df[df[split_col] == s]
        row = {"split": s, "studies": len(d), "pct_of_studies": round(100 * len(d) / len(df), 1),
               "patients": d["patient_proxy"].nunique()}
        for c in tag_cols:
            row[c.replace("tag_", "") + " %"] = round(100 * d[c].mean(), 1)
        for c in text_cols:
            row[c + " %"] = round(100 * d[c].mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("split")
