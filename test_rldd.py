import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import SCORES, holm, paired_tests
from preprocess import pack_faces, recording
from rldd import FOLDS, assignments, auc, perclos, smooth, temporal_features
from train import resample_mlp


class TestRLDD(unittest.TestCase):
    def test_manifest(self):
        folds = assignments()
        pd.testing.assert_frame_equal(folds, pd.read_csv(FOLDS, index_col=0))
        self.assertEqual(
            folds.test_fold.value_counts().sort_index().tolist(), [10, 10, 10, 9, 9]
        )
        for k in range(5):
            roles = folds[f"fold{k}"]
            self.assertEqual((roles == "calibration").sum(), 8)
            self.assertTrue(((roles == "test") == (folds.test_fold == k)).all())

    def test_special_recordings(self):
        self.assertEqual(recording(Path("46/0.m4v")), (46, 0))
        self.assertEqual(recording(Path("46/5.M4V")), (46, 5))
        self.assertEqual(recording(Path("32/10_2.mp4")), (32, 10))
        self.assertIsNone(recording(Path("32/101.mp4")))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "frames"
            data = np.arange(2 * 96 * 96).astype("uint8").reshape(2, 96, 96)
            raw.write_bytes(data.tobytes())
            dst = raw.with_suffix(".npz")
            pack_faces(raw, dst, 2)
            with np.load(dst) as z:
                np.testing.assert_array_equal(z["faces"], data)

    def test_features(self):
        d = pd.DataFrame(
            {
                "video_path": ["a", "a", "a", "b"],
                "frame_no": [2, 1, 3, 1],
                "ear": [0.1, 0.21, 0.3, 0.3],
                "mar": [0.2, 0.4, 0.5, 0.5],
                "head_tilt": [0] * 4,
            }
        )
        f = temporal_features(d)
        np.testing.assert_allclose(f.closure_count, [1, 0, 1, 0])
        np.testing.assert_allclose(f.perclos_true, [0.5, 0, 1 / 3, 0])
        np.testing.assert_allclose(perclos(d, window=2), [0.5, 0, 0.5, 0])
        self.assertAlmostEqual(f.ear_mar_ratio_roll[0], 0.155 / (0.3 + 1e-6))

    def test_smoothing(self):
        d = pd.DataFrame(
            {"video_path": ["a", "a", "a", "b"], "frame_no": [1, 21, 42, 1]}
        )
        np.testing.assert_allclose(smooth(d, [1, 0, 0, 1]), [1, 0.8, 0, 1])

    def test_sampling_policies(self):
        for y in [np.array([1, 0, 0, 1, 0]), np.array([1, 1, 0, 1, 0])]:
            x = np.arange(len(y))
            ix, legacy = resample_mlp(x, y, 42, "archived")
            np.testing.assert_array_equal(y[ix], legacy)
            self.assertEqual(sorted(np.bincount(legacy)), [2, 4])
            _, balanced = resample_mlp(x, y, 42, "minority")
            self.assertEqual(np.bincount(balanced).tolist(), [3, 3])

    def test_statistics(self):
        self.assertEqual(auc([0, 1, 0, 1], [0, 1, 1, 1]), 0.75)
        np.testing.assert_allclose(holm([0.2, 0.001, 0.03]), [0.2, 0.003, 0.06])
        pp = pd.DataFrame(0.5, index=range(1, 49), columns=SCORES)
        with tempfile.TemporaryDirectory() as tmp:
            paired_tests(pp, Path(tmp))
            t = pd.read_csv(Path(tmp) / "pairwise.csv")
            self.assertEqual(
                t.groupby("vs").size().to_dict(), {"LogReg": 14, "Rule-PERCLOS": 14}
            )
            self.assertTrue(t.p_holm.eq(1).all())


if __name__ == "__main__":
    unittest.main()
