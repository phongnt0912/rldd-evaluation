"""Reference utilities for participant-level RLDD evaluation (Python 3.10+)."""
import argparse
from collections import Counter, deque
import csv
from decimal import Decimal
from itertools import groupby
import math
import random
import sys

IDS = tuple(range(1, 49))
SIZES = (10, 10, 10, 9, 9)
MODELS = ("PERCLOS", "LogReg", "Hybrid-Calib", "LightGBM",
          "Hybrid-Calib-All", "MLP", "TCN", "EyeCNN")


def read_rows(path, columns):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not set(columns).issubset(rows.fieldnames or ()):
            raise ValueError(f"Required columns: {', '.join(columns)}")
        yield from rows


def new_assignment(seed):
    """Make a new partition for a sensitivity run, never infer historical folds."""
    ids = list(IDS)
    random.Random(seed).shuffle(ids)
    return dict(zip(ids, [f for f, n in enumerate(SIZES, 1) for _ in range(n)]))


def load_assignment(rows):
    assignment = {}
    for row in rows:
        pid = int(row["participant_id"])
        if pid in assignment:
            raise ValueError(f"Duplicate ID {pid}")
        assignment[pid] = int(row["test_fold"])
    if set(assignment) != set(IDS):
        raise ValueError("Expected exactly participant IDs 1 through 48")
    counts = Counter(assignment.values())
    if set(counts) != set(range(1, 6)) or sorted(counts.values()) != sorted(SIZES):
        raise ValueError("Expected folds 1 to 5 with sizes 10, 10, 10, 9, 9 in any order")
    return assignment


def perclos(rows, window=360, threshold=0.21):
    """Causal fraction below threshold over eligible frames, reset per recording."""
    if window <= 0 or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid window or threshold")
    state = {}
    for row in rows:
        pid, video = int(row["participant_id"]), row["video_id"].strip()
        frame, ear = int(row["frame_index"]), float(row["ear"])
        if pid not in IDS or not video or frame < 0 or not math.isfinite(ear):
            raise ValueError("Invalid participant, video, frame index or EAR")
        key = pid, video
        if key not in state:
            state[key] = (-1, deque(), 0)
        previous, history, closed = state[key]
        if frame <= previous:
            raise ValueError(f"Frame indices must increase for {key}")
        if len(history) == window:
            closed -= history.popleft()
        history.append(ear < threshold)
        closed += history[-1]
        state[key] = (frame, history, closed)
        yield pid, video, frame, closed / len(history)


def signed_rank(differences):
    """Two-sided signed-rank test with zeros dropped and tied ranks averaged.

    Compute both tails under independent random signs, conditional on magnitudes.
    Doubled ranks allow integral subset sums even with tied absolute differences.
    """
    ordered = sorted((d for d in differences if d), key=abs)
    rank = 1
    weights = []
    positive = 0
    for _, group in groupby(ordered, key=abs):
        block = list(group)
        doubled_rank = 2 * rank + len(block) - 1
        positive += doubled_rank * sum(d > 0 for d in block)
        weights.extend([doubled_rank] * len(block))
        rank += len(block)
    smaller = min(positive, sum(weights) - positive)
    counts = [1] + [0] * smaller
    for w in weights:
        for j in range(smaller, w - 1, -1):
            counts[j] += counts[j - w]
    p = min(1.0, 2 * sum(counts) / (2 ** len(weights)))
    return smaller / 2, p


def holm(pvalues):
    adjusted = [0.0] * len(pvalues)
    current = 0.0
    for i, j in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        current = max(current, (len(pvalues) - i) * pvalues[j])
        adjusted[j] = min(current, 1.0)
    return adjusted


def comparisons(rows):
    scores = {}
    for row in rows:
        pid = int(row["participant_id"])
        if pid in scores:
            raise ValueError(f"Duplicate ID {pid}")
        values = {m: Decimal(row[m]) for m in MODELS}
        if any(not x.is_finite() or not 0 <= x <= 1 for x in values.values()):
            raise ValueError(f"Invalid ROC-AUC for participant {pid}")
        scores[pid] = values
    if set(scores) != set(IDS):
        raise ValueError("Expected one complete row per participant, IDs 1 through 48")
    for baseline in ("PERCLOS", "LogReg"):
        family = []
        for model in MODELS:
            if model == baseline:
                continue
            diff = [scores[i][model] - scores[i][baseline] for i in IDS]
            w, p = signed_rank(diff)
            family.append((baseline, model, sum(d > 0 for d in diff),
                           diff.count(0), float(sum(diff) / len(diff)), w, p))
        for row, adj in zip(family, holm([r[-1] for r in family])):
            yield (*row, adj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    folds = commands.add_parser("folds", help="Replay a manifest or create a new partition")
    source = folds.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--new-seed", type=int, help="New illustrative split only")
    eye = commands.add_parser("perclos", help="Compute EAR-based PERCLOS")
    eye.add_argument("frames")
    eye.add_argument("--window", type=int, default=360)
    eye.add_argument("--threshold", type=float, default=0.21)
    commands.add_parser("stats", help="Compare paired participant AUCs").add_argument("scores")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.command == "folds":
        if args.manifest:
            assignment = load_assignment(read_rows(args.manifest, ("participant_id", "test_fold")))
        else:
            print("New illustrative partition. Historical assignments are unknown.", file=sys.stderr)
            assignment = new_assignment(args.new_seed)
        writer.writerow(("participant_id", "test_fold"))
        writer.writerows(sorted(assignment.items()))
    elif args.command == "perclos":
        columns = ("participant_id", "video_id", "frame_index", "ear")
        writer.writerow((*columns[:3], "perclos"))
        writer.writerows(perclos(read_rows(args.frames, columns), args.window, args.threshold))
    else:
        writer.writerow(("reference", "model", "wins", "ties", "mean_difference",
                         "W", "p_two_sided", "p_holm"))
        writer.writerows(comparisons(read_rows(args.scores, ("participant_id", *MODELS))))


if __name__ == "__main__":
    main()
