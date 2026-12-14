"""Vergleicht den Einzelbildpfad mit demselben Bild in einer Testsequenz."""
import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

import patchcoremodell as pc
from Preprocessing import load_sequence


class SmallExtractor(torch.nn.Module):
    def forward(self, x):
        features = x[:, :1, ::2, ::2].permute(0, 2, 3, 1)
        return features, features.shape[1:3]


class SingleImageTest(unittest.TestCase):
    def test_same_raw_image_and_sequence_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root / "images"
            store = root / "store"
            frames.mkdir()
            (store / "shards").mkdir(parents=True)
            image = frames / "0001.png"
            self.assertTrue(cv2.imwrite(str(image), np.arange(240, dtype=np.uint8).reshape(8, 10, 3)))
            prep = dict(channel="red", roi=[1, 7, 1, 9], out_size_width_height=[4, 4])
            sequence, _ = load_sequence(frames, prep["roi"], (4, 4), prep["channel"])
            np.save(root / "test.npy", np.repeat(sequence, 3, axis=0))
            (root / "stats.json").write_text(json.dumps(dict(mean=0.25, std=0.15)))
            (root / "config.json").write_text(json.dumps(prep))
            rows = [
                dict(bottle_id=name, group_id=name, split=split, fold=fold, label=0,
                     lag=0, direction="backward", n_frames=3, valid_start=0, valid_end=3, path="test.npy")
                for name, split, fold in [("train", "trainval", 0), ("test", "test", -1)]
            ]
            pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
            pd.DataFrame({"bottle_id": ["train"]}).to_csv(store / "manifest.csv", index=False)
            (store / "store.json").write_text(json.dumps(dict(input_hw=[4, 4], random_weights=False, dim=1)))
            np.save(store / "shards/train.npy", np.array([[[1.]], [[2.]]], dtype=np.float16))
            np.save(store / "shards/train_phase.npy", np.array([0.25, 0.75]))
            settings = dict(version=2, inputs=str(root), train_folds=[0], phase_centers=2,
                            phase_halfwidth=0.25, distance_mode="absolute", coreset_ratio=1.0,
                            sigma=1.0, pixel_percent=1.0, frame_stride_eval=1, phase_bins=2)
            settings["file_versions"] = [p.stat().st_mtime_ns for p in
                                         (root / "index.csv", root / "stats.json", store / "store.json", store / "manifest.csv")]
            run = root / "result"
            run.mkdir()
            (run / "config.json").write_text(json.dumps(dict(store=str(store))))
            reference = pc.PhaseCalibration(2)
            reference.cells["backward|1"] = [0.2, 0.5]
            cal = dict(settings=settings, calibration_groups=[], phase=reference.to_dict(), thresholds={"frame_score": 1})
            (run / "calibration.json").write_text(json.dumps(cal))
            opts = argparse.Namespace(**settings, store=store, eval_split="test", eval_folds=None,
                                      workers=0, bs=1, save_maps=False, faiss_threads=0, faiss_add_chunk=128)
            args = argparse.Namespace(run=run, image=image, frame_index=2, n_frames=3, direction="backward",
                                      inputs=None, store=None)
            with patch.object(pc, "FeatureExtractor", return_value=SmallExtractor()), redirect_stdout(io.StringIO()) as log:
                batch, _ = pc.score_frames(opts, [])
                pc.cmd_score_image(args)
            result = json.loads(log.getvalue()[log.getvalue().rindex("{"):])
            expected = pc.apply_frame_calibration(batch, reference).sort_values("phase").iloc[-1]
            self.assertAlmostEqual(result["score_raw"], expected.score_raw)
            self.assertAlmostEqual(result["score"], expected.score)
            self.assertEqual(result["prediction_score"], int(expected.score > 1))
