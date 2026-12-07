#!/usr/bin/env python3
"""Watershed, Sobel, Haar-Wavelets und neuronale Fuzzy-One-Class-SVM für Glasflakons.

Liest uint8-Sequenzen und index.csv aus Preprocessing.py. build verwendet gute
trainval-Gruppen, score wertet jeden gültigen Frame im Testsplit aus.
Abhängigkeiten: numpy, pandas, scipy, scikit-learn, joblib.
Beispiel:
  python fuzzysvmmodell.py build --inputs Input_typ_1_neu_2 --store FuzzySVM_Store
  python fuzzysvmmodell.py score --inputs Input_typ_1_neu_2 --store FuzzySVM_Store --output FuzzySVM_Result

Pro gültigem Frame werden 34 Merkmale aus segmentierten Intensitäten, Kanten und
Haar-Details gebildet. Ein Autoencoder mit acht versteckten Neuronen rekonstruiert
die standardisierten Merkmale. Die SVM verarbeitet Merkmale und absolute Residuen.
Das Fuzzy-Gewicht sinkt mit dem mittleren Rekonstruktionsfehler eines Trainingsframes.

score_raw = negativer SVM-Entscheidungswert. score = relativ zur Scanphase und
Richtung kalibrierter Wert. Die Flakonentscheidung prediction_score_topk_max_direction
verwendet den höheren der beiden Top-k-Mittelwerte. Ein Wert oberhalb der im
Build bestimmten Schwelle ergibt Label 1. Frame-Labels stammen vom Gesamtflakon.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from bottle_scoring import aggregate_scores, apply_frame_calibration, evaluate
from phase_calibration import PhaseCalibration


def segment(image, gradient):
    """Markergesteuertes Watershed auf dem Sobel-Betrag mit hellen Saatregionen."""
    low, high = float(image.min()), float(image.max())
    if high == low:
        return np.zeros(image.shape, np.int32)
    # Eine relative Mindesthöhe trennt auf dunklen Laserbildern die beiden Marker.
    dark = np.clip(np.quantile(image, .30), low + .05 * (high - low), low + .25 * (high - low))
    background = image <= dark
    peak = max(np.quantile(image, .90), low + .30 * (high - low))
    seeds = (image >= peak) & ~background
    markers, n = ndi.label(seeds)
    if n == 0:
        return np.zeros(image.shape, np.int32)
    markers[background] = -1
    relief = np.rint(gradient * (255 / max(float(gradient.max()), 1e-8)))
    return ndi.watershed_ift(relief.astype(np.uint8), markers)


def detail_features(image, mask):
    """Zwei orthonormale 2D-Haar-Stufen, Randfortsetzung bei ungerader Größe."""
    band = image
    support = mask
    values = []
    for _ in range(2):
        pad = ((0, band.shape[0] % 2), (0, band.shape[1] % 2))
        band = np.pad(band, pad, mode="edge")
        support = np.pad(support, pad, mode="edge")
        a, b = band[::2, ::2], band[::2, 1::2]
        c, d = band[1::2, ::2], band[1::2, 1::2]
        support = (support[::2, ::2] | support[::2, 1::2] |
                   support[1::2, ::2] | support[1::2, 1::2])
        for detail in ((a+b-c-d)/2, (a-b+c-d)/2, (a-b-c+d)/2):
            # Globale Energie erhält auch Hinweise außerhalb der hellen Segmente.
            energy = np.square(detail)
            values.extend((energy.mean(), energy[support].mean() if support.any() else 0,
                           np.max(np.abs(detail))))
        band = (a+b+c+d)/2
    return values


def frame_features(frame):
    image = frame.astype(np.float32) / 255
    smooth = ndi.gaussian_filter(image, sigma=1)
    gx = ndi.sobel(smooth, axis=1) / 8
    gy = ndi.sobel(smooth, axis=0) / 8
    gradient = np.hypot(gx, gy)
    labels = segment(smooth, gradient)
    mask = labels > 0
    sizes = np.bincount(labels[mask]) if mask.any() else np.zeros(1, dtype=int)
    areas = sizes[sizes > 0] / image.size
    features = [image.mean(), image.std(), mask.mean(), len(areas),
                areas.max(initial=0), np.abs(gx).mean(), np.abs(gy).mean(),
                gradient.mean(), np.quantile(gradient, .99), gradient.max()]
    for region in (mask, ~mask):
        if region.any():
            features.extend((image[region].mean(), gradient[region].mean(),
                             gradient[region].max()))
        else:
            features.extend((0., 0., 0.))
    return features + detail_features(image, mask)


def read_index(root):
    df = pd.read_csv(root / "index.csv", dtype={k: str for k in
                     ("bottle_id", "group_id", "group", "direction", "path")}, keep_default_na=False)
    if "group_id" not in df:
        if "group" not in df:
            raise ValueError("Physische Flakon-ID fehlt (group_id oder group).")
        df["group_id"] = df["group"]
    cols = {"split", "label", "group_id", "bottle_id", "path", "direction",
            "valid_start", "valid_end", "n_frames"}
    if missing := cols - set(df):
        raise ValueError(f"Fehlende Spalten in index.csv: {sorted(missing)}")
    if df.bottle_id.duplicated().any() or (df[["bottle_id", "group_id"]] == "").any().any():
        raise ValueError("Leere Flakon-ID oder doppelte bottle_id in index.csv.")
    if not df.label.isin([0, 1]).all() or (df.groupby("group_id").label.nunique() != 1).any():
        raise ValueError("Pro Flakon wird genau ein binäres Label erwartet.")
    if (df.groupby("group_id").split.nunique() != 1).any():
        raise ValueError("Eine physische Flasche kommt in mehreren Splits vor.")
    return df


def feature_batches(root, rows, stride):
    for row in rows.itertuples(index=False):
        seq = np.load(root / row.path, mmap_mode="r", allow_pickle=False)
        if seq.ndim != 3 or seq.dtype != np.uint8 or seq.shape[0] != row.n_frames:
            raise ValueError(f"{row.path}: uint8-Array (n_frames,H,W) erwartet.")
        if not (0 <= row.valid_start < row.valid_end <= row.n_frames) or min(seq.shape[1:]) == 0:
            raise ValueError(f"{row.path}: ungültiger Bild- oder Framebereich.")
        indices = np.arange(row.valid_start, row.valid_end, stride, dtype=int)
        source = (indices + int(getattr(row, "lag", 0))).clip(0, len(seq) - 1)
        features = np.asarray([frame_features(seq[t]) for t in source])
        meta = pd.DataFrame(dict(bottle_id=row.bottle_id, group_id=row.group_id,
                                 direction=row.direction, label=row.label, frame_idx=indices,
                                 source_frame_idx=source, phase=indices / row.n_frames))
        yield meta, features


def neural_features(autoencoder, scaled):
    residual = np.abs(scaled - autoencoder.predict(scaled))
    return np.column_stack((scaled, residual)), residual.mean(axis=1)


def fit_model(features, seed):
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features)
    # Neuronaler Flaschenhals: Aus den Bildmerkmalen dieselben Merkmale rekonstruieren.
    net = MLPRegressor(hidden_layer_sizes=(8,), activation="tanh",
                       max_iter=1500, random_state=seed).fit(scaled, scaled)
    representation, errors = neural_features(net, scaled)
    # Weiche Zugehörigkeit zur Gutklasse. Untypische Gutframes bleiben im Training.
    typical_error = max(float(np.median(errors)), 1e-8)
    weights = .2 + .8 / (1 + errors / typical_error)
    svm = OneClassSVM(kernel="rbf", nu=.05).fit(representation, sample_weight=weights / weights.mean())
    return dict(scaler=scaler, net=net, svm=svm)


def score_frames(model, root, rows):
    frames = []
    for meta, x in feature_batches(root, rows, stride=1):
        scaled = model["scaler"].transform(x)
        rep, errors = neural_features(model["net"], scaled)
        meta["reconstruction_error"] = errors
        meta["score"] = -model["svm"].decision_function(rep)
        frames.append(meta)
    return pd.concat(frames, ignore_index=True)


def build(args):
    df = read_index(args.inputs)
    good = df[(df.split == "trainval") & (df.label == 0)]
    groups = sorted(good.group_id.unique())
    if len(groups) < 2:
        raise ValueError("Mindestens zwei gute trainval-Flakons für Training und Kalibrierung nötig.")
    n = min(len(groups)-1, max(1, int(np.ceil(len(groups) * args.calibration_fraction))))
    rng = np.random.default_rng(args.seed)
    holdout = sorted(rng.choice(groups, n, replace=False).tolist())
    is_val = good.group_id.isin(holdout)
    print(f"Training: {len(groups)-n} Gutflakons. Kalibrierung: {n} Gutflakons.", flush=True)
    train = np.concatenate([x for _, x in feature_batches(args.inputs, good[~is_val], args.frame_stride)])
    model = fit_model(train, args.seed)
    calibration = score_frames(model, args.inputs, good[is_val])
    phase = PhaseCalibration(args.phase_bins).fit(calibration)
    levels = aggregate_scores(apply_frame_calibration(calibration, phase), args.topk)
    thresholds = {f"{level}_{col}": float(data[col].quantile(args.threshold_quantile))
                  for level, (data, cols) in levels.items() for col in cols}
    model["calibration"] = dict(phase=phase.to_dict(), thresholds=thresholds,
                                train_groups=sorted(set(groups)-set(holdout)), calibration_groups=holdout,
                                topk=args.topk, threshold_quantile=args.threshold_quantile,
                                seed=args.seed, calibration_fraction=args.calibration_fraction,
                                frame_stride=args.frame_stride)
    args.store.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.store, delete=False) as handle:
        temp = Path(handle.name)
    try:
        joblib.dump(model, temp, compress=3)
        temp.replace(args.store / "model.joblib")
    finally:
        temp.unlink(missing_ok=True)
    print(f"Modell gespeichert. Flakonschwelle (Top-k, auffälligste Richtung): "
          f"{thresholds['group_score_topk_max_direction']:.5g}")


def score(args):
    model = joblib.load(args.store / "model.joblib")
    cfg = model["calibration"]
    df = read_index(args.inputs)
    test = df[df.split == "test"]
    if test.empty:
        raise ValueError("Keine Testaufnahmen in index.csv.")
    fitted = set(cfg["train_groups"]) | set(cfg["calibration_groups"])
    if overlap := fitted.intersection(test.group_id):
        raise ValueError(f"Test enthält bereits verwendete Flakons: {sorted(overlap)}")
    frames = score_frames(model, args.inputs, test)
    relative = apply_frame_calibration(frames, PhaseCalibration.from_dict(cfg["phase"]))
    levels = aggregate_scores(relative, cfg["topk"])
    metrics = evaluate(levels, cfg["thresholds"])
    args.output.mkdir(parents=True, exist_ok=True)
    for level, name in (("frame", "frame"), ("sweep", "bottle"), ("group", "group")):
        levels[level][0].to_csv(args.output / f"{name}_scores.csv", index=False)
    for name, data in (("metrics", metrics), ("calibration", cfg)):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{len(levels['group'][0])} Testflakons ausgewertet: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("build", help="Gutmodell trainieren und kalibrieren")
    test = sub.add_parser("score", help="Festes Modell auf dem Testsplit auswerten")
    for p in (train, test):
        p.add_argument("--inputs", type=Path, required=True)
        p.add_argument("--store", type=Path, required=True)
    train.add_argument("--frame-stride", type=int, default=4, help="Schrittweite nur beim Fit")
    train.add_argument("--calibration-fraction", type=float, default=.2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--phase-bins", type=int, default=10, help="0 deaktiviert die Phasenkalibrierung")
    train.add_argument("--threshold-quantile", type=float, default=.95, help="1.0 verwendet das Kalibriermaximum")
    train.add_argument("--topk", type=int, default=5)
    test.add_argument("--output", "--out", type=Path, required=True)
    test.add_argument("--split", choices=["test"], default="test")
    args = parser.parse_args()
    if args.command == "build":
        if not (args.frame_stride > 0 and args.topk > 0 and args.phase_bins >= 0 and
                0 < args.calibration_fraction < 1 and 0 < args.threshold_quantile <= 1 and args.seed >= 0):
            parser.error("Ungültige Schrittweite, Top-k, Phasenanzahl, Kalibrierung oder Seed.")
        build(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
