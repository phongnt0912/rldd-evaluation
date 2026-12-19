"""Participant assignments, causal features and the label-selection audit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 42
FEATURES = [
    "ear",
    "mar",
    "ear_roll_mean",
    "ear_roll_std",
    "mar_roll_mean",
    "mar_roll_std",
    "mar_diff",
    "ear_mar_ratio_roll",
    "perclos_true",
    "closure_count",
    "head_tilt_roll_std",
]
FOLDS = Path(__file__).parent / "splits" / "folds.csv"


def assignments():
    # The experiment converted parsed integer IDs to strings before sorting.
    ids = np.unique(np.arange(1, 49).astype(str))

    def split(pool):
        shuffled = np.random.RandomState(SEED).permutation(np.unique(pool))
        n = int(np.ceil(0.2 * len(pool)))
        return shuffled[n:], shuffled[:n]

    dev, test = split(ids)
    train, val = split(dev)
    parts = pd.DataFrame(index=ids)
    parts.index.name = "participant_id"
    shuffled = np.random.default_rng(SEED).permutation(ids)
    parts.loc[shuffled, "test_fold"] = np.arange(len(ids)) % 5
    parts["test_fold"] = parts.test_fold.astype(int)
    for name, group in [("train", train), ("validation", val), ("test", test)]:
        parts.loc[group, "seed42_split"] = name
    for k in range(5):
        mask = parts.test_fold == k
        pool = ids[~mask]
        cal = np.random.default_rng(SEED + k).choice(pool, size=8, replace=False)
        parts[f"fold{k}"] = np.where(mask, "test", "fit")
        parts.loc[cal, f"fold{k}"] = "calibration"
    parts.index = parts.index.astype(int)
    return parts.sort_index()


def load_frames(csv):
    df = pd.read_csv(csv)
    if not np.array_equal(df.frame_index, np.arange(len(df))):
        raise ValueError("Expected original CSV order with contiguous frame_index")
    d = df.loc[df.label.isin([0, 2])].copy().reset_index(drop=True)
    if (
        d.duplicated(["video_path", "frame_no"]).any()
        or not np.isfinite(d[["ear", "mar", "head_tilt"]]).all().all()
    ):
        raise ValueError("Missing landmarks or duplicate frames")
    if (
        set(d.participant) != set(range(1, 49))
        or d.groupby("participant").label.nunique().min() != 2
    ):
        raise ValueError(
            "Expected Alert and Drowsy recordings for participants 1 to 48"
        )
    d["binary_label"] = (d.label == 2).astype(int)
    d.attrs["source_rows"] = len(df)
    return d


def valid(d):
    return (d.ear.between(0.05, 0.5) & d.mar.between(0, 1)).to_numpy()


def video_indices(d):
    for _, g in d.groupby("video_path", sort=False):
        yield g.sort_values("frame_no").index.to_numpy()


def perclos(d, threshold=0.21, window=360):
    result = pd.Series(index=d.index, dtype=float)
    for ix in video_indices(d):
        closed = d.loc[ix, "ear"].lt(threshold)
        result.loc[ix] = closed.rolling(window, min_periods=1).mean()
    return result


def temporal_features(d):
    df = d.copy()
    df["perclos_true"] = perclos(d)
    for ix in video_indices(d):
        g = d.loc[ix]
        rolling = g[["ear", "mar", "head_tilt"]].rolling(5, min_periods=1)
        means = rolling.mean()
        df.loc[ix, ["ear_roll_mean", "mar_roll_mean"]] = means[
            ["ear", "mar"]
        ].to_numpy()
        df.loc[ix, ["ear_roll_std", "mar_roll_std", "head_tilt_roll_std"]] = (
            rolling.std().fillna(0).to_numpy()
        )
        df.loc[ix, "mar_diff"] = g.mar.diff().fillna(0)
        df.loc[ix, "ear_mar_ratio_roll"] = means.ear / (means.mar + 1e-6)
        onsets = g.ear.lt(0.21).astype(int).diff().eq(1)
        df.loc[ix, "closure_count"] = onsets.rolling(360, min_periods=1).sum()
    return df


def smooth(d, scores, beta=0.8):
    frames = d.frame_no.to_numpy()
    values = np.asarray(scores, np.float32)
    result = np.empty_like(values)
    for ix in video_indices(d):
        prev = None
        last = None
        for i in ix:
            p = float(values[i])
            prev = (
                p
                if prev is None or frames[i] - last > 20
                else beta * prev + (1 - beta) * p
            )
            result[i] = prev
            last = frames[i]
    return result


def auc(labels, scores):
    pos = np.asarray(labels, bool)
    n = int(pos.sum())
    if not 0 < n < len(pos):
        raise ValueError("Both classes are required")
    return (rankdata(scores)[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n))


def selection_audit(d):
    """Use labels only here to reconstruct the historical selection bias."""
    roles = d.participant.map(assignments().seed42_split)
    train = d.loc[roles == "train"]
    test = d.loc[roles == "test"]
    low, median = train.ear.quantile([0.25, 0.5])
    high = train.mar.quantile(0.75)
    keep = ((test.binary_label == 0) & (test.ear > median)) | (
        (test.binary_label == 1) & ((test.ear < low) | (test.mar > high))
    )
    rows = []
    for label, g in [("filtered", test.loc[keep]), ("eligible", test)]:
        rows.append(
            [
                label,
                len(g),
                int((g.binary_label == 0).sum()),
                int(g.binary_label.sum()),
                auc(g.binary_label, perclos(g) > 0),
                auc(g.binary_label, -g.ear),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "set",
            "frames",
            "alert",
            "drowsy",
            "auc_any_closure",
            "auc_negative_ear",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    pd.testing.assert_frame_equal(assignments(), pd.read_csv(FOLDS, index_col=0))
    print("Verified participant assignments against splits/folds.csv")
    if args.csv:
        print(selection_audit(load_frames(args.csv)).to_string(index=False))
