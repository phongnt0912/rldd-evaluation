"""Evaluate fold predictions or repeat paired tests from the participant AUC file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

from rldd import assignments, auc, load_frames, perclos, selection_audit, smooth, valid

MODELS = [
    "Rule-PERCLOS",
    "LogReg",
    "LightGBM",
    "MLP",
    "TCN",
    "EyeCNN",
    "Hybrid-Calib",
    "Hybrid-Calib-All",
]
SCORES = [name + suffix for name in MODELS for suffix in ("", "+EMA")]


def interval(values):
    avg = np.mean(values)
    h = t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return avg, avg - h, avg + h


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


def compare(pp, model, ref):
    diff = pp[model] - pp[ref]
    p = wilcoxon(diff).pvalue if diff.ne(0).any() else 1.0
    return [
        model,
        ref,
        *interval(diff),
        int((diff > 0).sum()),
        int((diff < 0).sum()),
        int((diff == 0).sum()),
        p,
    ]


def paired_tests(pp, out):
    if (
        not pp.index.sort_values().equals(assignments().index)
        or not np.isfinite(pp[SCORES]).all().all()
    ):
        raise ValueError("Expected one complete row per participant")
    cols = [
        "Model",
        "vs",
        "dAUC_mean",
        "CI_lo",
        "CI_hi",
        "n_win",
        "n_loss",
        "n_tie",
        "p_wilcoxon",
    ]
    families = []
    for ref in MODELS[:2]:
        rows = [compare(pp, s, ref) for s in SCORES if s.split("+")[0] != ref]
        family = pd.DataFrame(rows, columns=cols)
        family["p_holm"] = holm(family.p_wilcoxon)
        families.append(family)
    pd.concat(families).to_csv(out / "pairwise.csv", index=False)
    extra = compare(pp, "Hybrid-Calib+EMA", "LogReg+EMA")
    pd.DataFrame([extra], columns=cols).to_csv(out / "additional_ema.csv", index=False)


def read_predictions(d, folder):
    folds = d.participant.map(assignments().test_fold).to_numpy()
    scores = {name: np.full(len(d), np.nan, np.float32) for name in MODELS}
    for k in range(5):
        with np.load(folder / f"fold{k}_preds.npz", allow_pickle=False) as z:
            indices = z["te"]
            if not np.array_equal(indices, np.flatnonzero(folds == k)):
                raise ValueError(
                    f"Fold {k} does not match the CSV order or participant split"
                )
            for name in MODELS:
                if z[name].shape != indices.shape or not np.isfinite(z[name]).all():
                    raise ValueError(f"Invalid predictions for {name} in fold {k}")
                scores[name][indices] = z[name]
    np.testing.assert_array_equal(
        scores["Rule-PERCLOS"], perclos(d).to_numpy(np.float32)
    )
    for name in MODELS:
        scores[name + "+EMA"] = smooth(d, scores[name])
    return scores


def evaluate(d, folder, out):
    scores = read_predictions(d, folder)
    y = d.binary_label.to_numpy()
    groups = [g.index.to_numpy() for _, g in d.groupby("participant", sort=True)]
    pp = (
        assignments()[["test_fold"]]
        .rename(columns={"test_fold": "fold"})
        .rename_axis("participant")
    )
    pp["n"] = [len(ix) for ix in groups]
    summary = []
    confusion = []
    for name in SCORES:
        s = scores[name]
        pp[name] = [auc(y[ix], s[ix]) for ix in groups]
        a = pp[name]
        summary.append(
            [name, *interval(a), a.median(), auc(y, s), int((a < 0.5).sum())]
        )
        if name.split("+")[0] != "Rule-PERCLOS":
            tn, fp, fn, tp = np.bincount(2 * y + (s >= 0.5), minlength=4)
            confusion.append([name, tn, fp, fn, tp, tp / (tp + fn)])
    pp.to_csv(out / "v10_per_participant_auc.csv")
    pd.DataFrame(
        summary, columns=["Model", "mean", "lo", "hi", "median", "pooled", "below_half"]
    ).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(
        confusion, columns=["Model", "TN", "FP", "FN", "TP", "Drowsy_Recall"]
    ).to_csv(out / "operating_points.csv", index=False)
    paired_tests(pp, out)
    selection_audit(d).to_csv(out / "selection.csv", index=False)
    rows = []

    def add(name, condition, s, mask):
        parts = [ix[mask[ix]] for ix in groups]
        rows.append(
            [
                name,
                condition,
                *interval([auc(y[ix], s[ix]) for ix in parts]),
                auc(y[mask], s[mask]),
            ]
        )

    all_frames = np.ones(len(d), bool)
    after_start = d.groupby("video_path").frame_no.rank(method="first").to_numpy() > 360
    plausible = valid(d)
    for name in ["Rule-PERCLOS", "LogReg+EMA", "MLP+EMA"]:
        for condition, mask in [
            ("all", all_frames),
            ("exclude_first_360", after_start),
            ("valid", plausible),
        ]:
            add(name, condition, scores[name], mask)
    for threshold in [0.17, 0.19, 0.21, 0.23, 0.25]:
        add(
            "Rule-PERCLOS",
            f"EAR_{threshold}",
            perclos(d, threshold).to_numpy(np.float32),
            all_frames,
        )
    pd.DataFrame(
        rows, columns=["Model", "condition", "mean", "lo", "hi", "pooled"]
    ).to_csv(out / "sensitivity.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path)
    group.add_argument("--participants", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    args = p.parse_args()
    if bool(args.csv) != bool(args.predictions):
        p.error("Supply --csv with --predictions, or --participants alone")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.participants:
        paired_tests(
            pd.read_csv(
                args.participants, index_col="participant", float_precision="round_trip"
            ),
            args.out,
        )
    else:
        evaluate(load_frames(args.csv), args.predictions, args.out)
    print("Saved results to", args.out)
