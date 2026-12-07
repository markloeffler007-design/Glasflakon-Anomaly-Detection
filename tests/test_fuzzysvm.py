import json
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace

import joblib
import numpy as np
import pandas as pd

from fuzzysvmmodell import build, detail_features, frame_features, score, segment


class FuzzySvmTest(unittest.TestCase):
    def test_wavelet_and_markers(self):
        image = np.array([[0, 1], [0, 1]], dtype=np.float32)
        values = detail_features(image, np.ones_like(image, dtype=bool))
        np.testing.assert_allclose(values[:9], [0, 0, 0, 1, 1, 1, 0, 0, 0])
        labels = segment(image, np.ones_like(image))
        self.assertTrue((labels[:, 0] < 0).all())
        self.assertTrue((labels[:, 1] > 0).all())
        for value in (0, 255):
            features = frame_features(np.full((11, 13), value, dtype=np.uint8))
            self.assertTrue(np.isfinite(features).all())
            self.assertEqual(features[2], 0)

    def test_build_and_score_disjoint_bottles(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(inputs=root, output=root / "results", store=root / "store",
                             phase_bins=2, seed=42, calibration_fraction=.25,
                             topk=3, threshold_quantile=1., frame_stride=2)
            records = []
            for group in range(7):
                for direction in ("hin", "rueck"):
                    bottle = f"{group}_{direction}"
                    seq = rng.integers(0, 20, (9, 15, 17), dtype=np.uint8)
                    seq[:, 2:13, 7:9] += int(rng.integers(90, 130))
                    if group == 6:
                        seq[5, 3:10, 4:13] = 240
                    # Testsequenzen sind beim Fit absichtlich noch nicht auf der Platte.
                    if group < 5:
                        np.save(root / bottle, seq)
                    else:
                        np.save(root / (bottle + "_held"), seq)
                    records.append(dict(bottle_id=bottle, group_id=f"g{group}", label=int(group==6),
                                        direction=direction, path=bottle+".npy", lag=1,
                                        valid_start=1, valid_end=8, n_frames=9,
                                        split="trainval" if group < 5 else "test"))
            index = pd.DataFrame(records)
            index.to_csv(root / "index.csv", index=False)
            build(args)
            for path in root.glob("*_held.npy"):
                path.rename(root / path.name.replace("_held", ""))
            score(args)
            cfg = json.loads((args.output / "calibration.json").read_text())
            self.assertTrue(set(cfg["train_groups"]).isdisjoint(cfg["calibration_groups"]))
            self.assertEqual(set(cfg["train_groups"] + cfg["calibration_groups"]),
                             {f"g{i}" for i in range(5)})
            frames = pd.read_csv(args.output / "frame_scores.csv")
            self.assertEqual(len(frames), 2 * 2 * 7)
            self.assertTrue(np.all(frames.source_frame_idx == frames.frame_idx + 1))
            groups = pd.read_csv(args.output / "group_scores.csv")
            self.assertEqual(set(groups.group_id), {"g5", "g6"})
            np.testing.assert_allclose(groups.score_max_max_direction,
                                       frames.groupby("group_id").score.max())
            saved = joblib.load(args.store / "model.joblib")
            self.assertEqual(saved["calibration"]["thresholds"], cfg["thresholds"])
            index.loc[index.group_id == "g0", "split"] = "test"
            index.to_csv(root / "index.csv", index=False)
            with self.assertRaisesRegex(ValueError, "bereits verwendete"):
                score(args)
