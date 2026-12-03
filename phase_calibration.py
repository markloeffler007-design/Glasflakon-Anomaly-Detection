"""Robuste Frame-Score-Kalibrierung für die Glasflakon-Modelle."""

import numpy as np


# Untergrenze der Skala je Phasenzelle relativ zur globalen Skala, damit sehr ruhige
# Zellen die z-Scores nicht explodieren lassen.
MIN_SCALE_FRACTION = 0.25


def robust_stats(values):
    values = np.asarray(values, dtype=float)
    med = float(np.median(values))
    scale = float(np.median(np.abs(values - med)) * 1.4826)
    return med, max(scale, 1e-6)


class PhaseCalibration:
    """
    Robuste Standardisierung der Frame-Scores je (Richtung, Phasen-Bin) mit den
    Statistiken guter Validierungsframes.

    Hintergrund: Das Durchlichtbild einer guten Flasche ist je nach Position sehr
    unterschiedlich komplex, die Roh-Scores haben daher phasenabhängige Niveaus.
    Zellen mit zu wenigen Frames fallen auf die globalen Statistiken zurück.
    bins <= 0 schaltet die Kalibrierung ab (score_z == score).
    """

    def __init__(self, bins, min_count=8):
        self.bins = int(bins)
        self.min_count = int(min_count)
        self.global_stats = [0.0, 1.0]
        self.cells = {}

    def _key(self, direction, phase):
        b = min(int(max(phase, 0.0) * self.bins), self.bins - 1)
        return f"{direction}|{b}"

    def fit(self, df):
        if self.bins <= 0:
            return self
        med, scale = robust_stats(df["score"])
        self.global_stats = [med, scale]
        keys = [self._key(d, p) for d, p in zip(df["direction"], df["phase"])]
        for key, sub in df.assign(_key=keys).groupby("_key"):
            if len(sub) >= self.min_count:
                c_med, c_scale = robust_stats(sub["score"])
                self.cells[key] = [c_med, max(c_scale, MIN_SCALE_FRACTION * scale)]
        return self

    def transform(self, df):
        if self.bins <= 0:
            return df["score"].to_numpy(dtype=float).copy()
        out = []
        for d, p, s in zip(df["direction"], df["phase"], df["score"]):
            med, scale = self.cells.get(self._key(d, p), self.global_stats)
            out.append((s - med) / scale)
        return np.asarray(out, dtype=float)

    def to_dict(self):
        return {
            "bins": self.bins,
            "min_count": self.min_count,
            "global_stats": self.global_stats,
            "cells": self.cells,
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(data["bins"], data["min_count"])
        obj.global_stats = data["global_stats"]
        obj.cells = data["cells"]
        return obj
