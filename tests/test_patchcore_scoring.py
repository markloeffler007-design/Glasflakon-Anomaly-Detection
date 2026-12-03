import unittest

import pandas as pd

from patchcoremodell import aggregate_scores, apply_frame_calibration
from phase_calibration import PhaseCalibration


class RelativeFrameScoreTest(unittest.TestCase):
    def setUp(self):
        # Dieselbe Phase hat bei der Rückfahrt ein anderes Normalniveau.
        normal_frames = [
            (direction, phase, median + offset)
            for direction, phase, median in [
                ("forward", 0.25, 20), ("forward", 0.75, 4), ("backward", 0.75, 12)
            ]
            for offset in [-1, 1] * 4
        ]
        self.normal = pd.DataFrame(normal_frames, columns=["direction", "phase", "score"])
        self.frames = pd.DataFrame([
            ("hin", "forward", 0.25, 20),
            ("hin", "forward", 0.75, 10),
            ("hin", "forward", 0.75, 8),
            ("rueck", "backward", 0.75, 12),
        ], columns=["bottle_id", "direction", "phase", "score"]).assign(group_id="A", label=1)

    def test_relative_ranking_drives_sweep_and_group(self):
        reference = PhaseCalibration(2).fit(self.normal)
        scores = apply_frame_calibration(self.frames, reference)
        self.assertEqual(scores.loc[scores["score_raw"].idxmax(), "score_raw"], 20)
        self.assertEqual(scores.loc[scores["score"].idxmax(), "score_raw"], 10)
        self.assertEqual(scores.loc[0, "score"], 0)
        self.assertEqual(scores.loc[3, "score"], 0)

        levels = aggregate_scores(scores, topk=2)
        sweep = levels["sweep"][0].set_index("bottle_id")
        group = levels["group"][0].iloc[0]
        expected_topk = scores.loc[[1, 2], "score"].mean()
        self.assertAlmostEqual(sweep.loc["hin", "score_topk"], expected_topk)
        self.assertAlmostEqual(group["score_max_max_direction"], scores.loc[1, "score"])
        self.assertAlmostEqual(group["score_topk_mean_direction"], expected_topk / 2)

    def test_zero_bins_retains_original_scores(self):
        scores = apply_frame_calibration(self.frames, PhaseCalibration(0).fit(self.normal))
        self.assertEqual(scores["score"].tolist(), self.frames["score"].tolist())
