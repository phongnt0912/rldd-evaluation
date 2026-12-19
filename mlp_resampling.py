"""Retrain the MLP with the archived and the balanced resampling and compare them."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from evaluate import interval
from rldd import (
    FEATURES,
    SEED,
    assignments,
    auc,
    load_frames,
    smooth,
    temporal_features,
    valid,
)
from train import resample_mlp, train_mlp

POLICIES = ("archived", "minority")


def fit_fold(x, y, fit, test, k, policy, dst):
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        from contextlib import nullcontext as threadpool_limits
    with threadpool_limits(limits=1):
        model = train_mlp(x[fit], y[fit], SEED + k, policy)
        prob = model.predict_proba(x[test])[:, 1].astype("float32")
    _, resampled = resample_mlp(fit, y[fit], SEED + k, policy)
    np.savez_compressed(
        dst,
        te=test,
        MLP=prob,
        before=np.bincount(y[fit], minlength=2),
        after=np.bincount(resampled, minlength=2),
        epochs=model["mlp"].n_iter_,
    )
    return dst


def run(csv, out, archive, workers):
    d = load_frames(csv)
    roles = assignments()
    x = temporal_features(d)[FEATURES].to_numpy(dtype="float32")
    y = d.binary_label.to_numpy()
    people = d.participant.to_numpy()
    folds = []
    for k in range(5):
        role = d.participant.map(roles[f"fold{k}"]).to_numpy()
        folds.append(
            (np.flatnonzero((role == "fit") & valid(d)), np.flatnonzero(role == "test"))
        )

    jobs = []
    for policy in POLICIES:
        (out / policy).mkdir(parents=True, exist_ok=True)
        for k, (fit, test) in enumerate(folds):
            dst = out / policy / f"fold{k}_preds.npz"
            if not dst.exists():
                jobs.append((x, y, fit, test, k, policy, dst))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for dst in pool.map(fit_fold, *zip(*jobs)) if jobs else []:
            print("Saved", dst, flush=True)

    sources = {policy: out / policy for policy in POLICIES}
    if archive:
        sources = {"original": archive, **sources}
    counts, summary = [], []
    pp = roles[["test_fold"]].copy()
    for name, folder in sources.items():
        raw = np.full(len(y), np.nan, np.float32)
        for k, (fit, test) in enumerate(folds):
            with np.load(folder / f"fold{k}_preds.npz") as z:
                np.testing.assert_array_equal(z["te"], test)
                raw[test] = z["MLP"]
                if name in POLICIES:
                    counts.append(
                        [
                            k,
                            name,
                            SEED + k,
                            *z["before"],
                            *z["after"],
                            len(test),
                            int(z["epochs"]),
                        ]
                    )
        assert np.isfinite(raw).all()
        for suffix, s in (("", raw), ("+EMA", smooth(d, raw))):
            key = name + suffix
            pp[key] = [auc(y[people == i], s[people == i]) for i in pp.index]
            a = pp[key].to_numpy()
            summary.append(
                [key, *interval(a), np.median(a), auc(y, s), int((a < 0.5).sum())]
            )

    columns = ["fold", "policy", "seed", "fit_alert", "fit_drowsy"]
    columns += ["resampled_alert", "resampled_drowsy", "test_frames", "epochs"]
    pd.DataFrame(counts, columns=columns).to_csv(out / "folds.csv", index=False)
    stats = pd.DataFrame(
        summary,
        columns=[
            "condition",
            "mean",
            "ci_low",
            "ci_high",
            "median",
            "pooled",
            "below_half",
        ],
    )
    stats.to_csv(out / "summary.csv", index=False)
    paired = []
    for suffix in ("", "+EMA"):
        a, b = pp["minority" + suffix], pp["archived" + suffix]
        diff = (a - b).to_numpy()
        paired.append(
            [
                "minority" + suffix,
                "archived" + suffix,
                *interval(diff),
                int((diff > 0).sum()),
                int((diff < 0).sum()),
                int((diff == 0).sum()),
                wilcoxon(a, b).pvalue,
            ]
        )
    paired = pd.DataFrame(
        paired,
        columns=[
            "model",
            "reference",
            "mean_diff",
            "ci_low",
            "ci_high",
            "wins",
            "losses",
            "ties",
            "p",
        ],
    )
    paired.to_csv(out / "paired.csv", index=False)
    print(stats.round(4).to_string(index=False))
    print(paired.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/mlp_resampling"))
    p.add_argument(
        "--archive", type=Path, help="Folder with the archived fold predictions"
    )
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    run(args.csv, args.out, args.archive, args.workers)
