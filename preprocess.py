"""Sample the 48-participant RLDD mirror and write aligned grayscale crops and features."""

import argparse
import csv
import json
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

LABELS = {0: (0, "Alert"), 5: (1, "LowVig"), 10: (2, "Drowsy")}
EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
FACE_SIZE = 96
TARGET_FPS = 6
SECONDS = 600
EYES = [[33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]]
MOUTH = [61, 37, 267, 291, 314, 84]


def recording(path):
    stem = re.split(r"[_-]", path.stem)[0]
    if path.suffix.lower() not in EXTS or stem not in {"0", "5", "10"}:
        return None
    if not path.parent.name.isdecimal() or not 1 <= int(path.parent.name) <= 48:
        return None
    return int(path.parent.name), int(stem)


def ratio(points, indices):
    from scipy.spatial.distance import euclidean

    a, b, c, d, e, f = [points[i] for i in indices]
    return (euclidean(b, f) + euclidean(c, e)) / (2 * euclidean(a, d) + 1e-6)


def frames(path, model):
    import cv2
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        step = max(1, round(fps / TARGET_FPS))
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            for number in range(1, int(SECONDS * fps) + 1):
                ok, image = cap.read()
                if not ok:
                    break
                if number % step:
                    continue
                h, w = image.shape[:2]
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                detected = detector.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                if not detected.face_landmarks:
                    continue
                points = [(p.x * w, p.y * h) for p in detected.face_landmarks[0]]
                xs, ys = zip(*points)
                x1, x2 = max(0, int(min(xs)) - 20), min(w, int(max(xs)) + 20)
                y1, y2 = max(0, int(min(ys)) - 20), min(h, int(max(ys)) + 20)
                if x2 <= x1 or y2 <= y1:
                    continue
                gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                face = cv2.resize(gray, (FACE_SIZE, FACE_SIZE))
                ear = sum(ratio(points, eye) for eye in EYES) / 2
                mar = ratio(points, MOUTH)
                nose, chin = points[1], points[152]
                tilt = abs(nose[0] - chin[0]) / (abs(nose[1] - chin[1]) + 1e-6)
                yield (
                    number,
                    round(float(np.float32(fps)), 2),
                    step,
                    *(float(np.float32(x)) for x in (ear, mar, tilt)),
                    face,
                )
    finally:
        cap.release()


def pack_faces(raw, filename, count):
    shape = (count, FACE_SIZE, FACE_SIZE)
    if raw.stat().st_size != int(np.prod(shape)):
        raise ValueError("Face bytes and CSV count disagree")
    with (
        zipfile.ZipFile(
            filename, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as z,
        z.open("faces.npy", "w", force_zip64=True) as dst,
        raw.open("rb") as src,
    ):
        np.lib.format.write_array_header_1_0(
            dst, {"descr": "|u1", "fortran_order": False, "shape": shape}
        )
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def extract(root, model, out):
    videos = [
        (p, recording(p))
        for p in sorted(root.rglob("*"))
        if p.is_file() and recording(p)
    ]
    expected = Counter((i, l) for i in range(1, 49) for l in LABELS)
    expected[32, 10] += 1
    if Counter(key for _, key in videos) != expected:
        raise ValueError(
            "Expected the 145 study recordings, including both Drowsy files for participant 32 and M4V for 46"
        )
    out.mkdir(parents=True, exist_ok=True)
    files = ["rldd_features.csv", "faces.npz", "preprocess_summary.json"]
    if any((out / f).exists() for f in files):
        raise FileExistsError("Select a new output directory to keep the existing data")
    counts = Counter()
    index = 0
    with tempfile.TemporaryDirectory(dir=out) as folder:
        work = Path(folder)
        raw = work / "faces.raw"
        with (
            (work / files[0]).open("w", newline="", encoding="utf8") as stream,
            raw.open("wb") as crops,
        ):
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "frame_index",
                    "video_path",
                    "video_name",
                    "participant",
                    "frame_no",
                    "raw_label",
                    "label",
                    "label_name",
                    "video_fps",
                    "sample_interval",
                    "ear",
                    "mar",
                    "head_tilt",
                    "backend",
                    "preprocess_version",
                ]
            )
            for path, (participant, raw_label) in videos:
                label, name = LABELS[raw_label]
                start = index
                for number, fps, step, ear, mar, tilt, face in frames(path, model):
                    writer.writerow(
                        [
                            index,
                            path.as_posix(),
                            path.name,
                            participant,
                            number,
                            raw_label,
                            label,
                            name,
                            fps,
                            step,
                            ear,
                            mar,
                            tilt,
                            "mediapipe",
                            "v4-600s",
                        ]
                    )
                    crops.write(face.tobytes())
                    index += 1
                if index == start:
                    raise ValueError(f"No usable frames in {path}")
                counts[name] += index - start
                print(participant, path.name, index - start, flush=True)
        pack_faces(raw, work / files[1], index)
        summary = {
            "version": "v4-600s",
            "backend_used": "mediapipe",
            "target_fps": TARGET_FPS,
            "max_seconds_per_video": SECONDS,
            "videos_processed": len(videos),
            "frames_total": index,
            "label_counts": counts,
            "faces_shape": [index, FACE_SIZE, FACE_SIZE],
            "face_dtype": "uint8",
        }
        (work / files[2]).write_text(json.dumps(summary, indent=2), encoding="utf8")
        for name in files:
            (work / name).rename(out / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/preprocessed"))
    args = p.parse_args()
    extract(args.videos, args.model, args.out)
