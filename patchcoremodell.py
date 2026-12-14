#!/usr/bin/env python3
"""
PatchCore mit persistentem Patch-Speicher, FAISS und Cross-Validation.

Befehle:
  build  Extrahiert Features aus guten trainval-Sequenzen und kalibriert Schwellen.
  score  Wertet eine Fold-Kombination oder das unabhängige Testset aus.
  score-image  Prüft ein neues Rohbild mit der Kalibrierung eines Score-Laufs.
  cv     Führt automatisch eine K-Fold-Cross-Validation durch und erstellt
         zusätzlich gepoolte Out-of-Fold-Metriken.

Beispiel:
  python patchcoremodell.py build --inputs ".\\Input" --store ".\\Store"

  python patchcoremodell.py cv --inputs ".\\Input" --store ".\\Store" \
      --out ".\\Output_CV" --folds 0 1 2 3 4

  python patchcoremodell.py score --inputs ".\\Input" --store ".\\Store" \
      --out ".\\Output_Test" --train-folds 0 1 2 3 4 --eval-split test

Wichtig:
- Der Patch-Speicher enthält nur gute Sequenzen aus trainval, niemals Testdaten.
- Bei CV wird der jeweils ausgewertete Fold aus der Trainingsbank ausgeschlossen.
- build kalibriert Schwellen an zurückgehaltenen guten Trainingsgruppen.
- score und cv verwenden die zur Trainingsbank und Score-Konfiguration passenden
  Schwellen. Fehlt eine Kalibrierung, wird sie vor der Auswertung nachgeholt.
- Ausgaben enthalten AUROC, AP, Accuracy, Precision, Recall, F1 und FPR.
- score_raw ist standardmäßig der Mittelwert des höchsten Prozents der geglätteten
  Patch-Distanzen, gemessen in Prozent der Merkmalsnorm des Referenzpatches.
- score gibt an, um wie viele robuste Streuungseinheiten der Frame über dem
  Median guter Kalibrierframes derselben Scanrichtung und Phase liegt.
  Bei weniger als acht Referenzframes in einem Abschnitt gelten die globalen
  Kalibrierwerte. Die gespeicherten Karten zeigen weiterhin die Patch-Distanzen.
  Alle Maxima, Top-k-Mittel und Entscheidungsschwellen verwenden diesen Score.
  --phase-bins 0 verwendet score_raw direkt. Zusammen mit --pixel-percent 0
  und --distance-mode absolute ergibt das wieder das absolute Pixelmaximum.
- Die Nearest-Neighbor-Suche erfolgt mit FAISS IndexFlatL2.
- IndexFlatL2 führt eine exakte Suche durch.
- FAISS liefert quadrierte L2-Distanzen. Diese werden vor der weiteren
  Verarbeitung wieder in normale L2-Distanzen umgerechnet.
- Zeitmessungen erfolgen pro Phasenzentrum direkt in der Konsole.
"""

import argparse
import hashlib
import shutil
from datetime import datetime
from tempfile import TemporaryDirectory
import json
import time
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader, Subset
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from bottle_dataset import BottleDataset
from phase_calibration import PhaseCalibration


RANDOM_WEIGHTS_SEED = 42


IMN_MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

IMN_STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- #
# Hilfsfunktionen für Zeitmessung
# --------------------------------------------------------------------------- #

def sync_device(device):
    """Synchronisiert CUDA vor Zeitmessungen."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def format_time(seconds):
    """Formatiert Sekunden lesbar."""
    if seconds < 60:
        return f"{seconds:.2f} s"

    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60

    if minutes < 60:
        return f"{minutes} min {remaining:.1f} s"

    hours = minutes // 60
    minutes = minutes % 60

    return f"{hours} h {minutes} min {remaining:.1f} s"


def print_timing(name, seconds, total):
    """Gibt eine Zeitmessung inklusive prozentualem Anteil aus."""
    percentage = 100.0 * seconds / total if total > 0 else 0.0

    print(
        f"    {name:<30}"
        f"{format_time(seconds):>15}"
        f"  ({percentage:5.1f} %)"
    )


# --------------------------------------------------------------------------- #
# Eingabe und Features
# --------------------------------------------------------------------------- #

def to_imagenet(x, mean, std):
    """Dataset-Normierung rückgängig machen und ImageNet-Normierung anwenden."""
    x = (x * std + mean).clamp(0, 1).repeat(1, 3, 1, 1)

    return (
        x - IMN_MEAN.to(x.device)
    ) / IMN_STD.to(x.device)


class FeatureExtractor(torch.nn.Module):
    """
    WideResNet50-2:
    - layer2 + layer3
    - Nachbarschaftsmittel
    - Dimensionsreduktion
    """

    def __init__(self, out_dim=1024, random_weights=False):
        super().__init__()

        weights = (
            None
            if random_weights
            else Wide_ResNet50_2_Weights.IMAGENET1K_V1
        )

        if random_weights:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(RANDOM_WEIGHTS_SEED)
                model = wide_resnet50_2(weights=None)
        else:
            model = wide_resnet50_2(weights=weights)

        self.stem = torch.nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1
        )

        self.l2 = model.layer2
        self.l3 = model.layer3

        self.out_dim = out_dim

        for param in self.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):

        f2 = self.l2(self.stem(x))
        f3 = self.l3(f2)

        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)

        f3 = F.interpolate(
            f3,
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        features = torch.cat([f2, f3], dim=1)

        batch, channels, height, width = features.shape

        features = (
            features.permute(0, 2, 3, 1)
            .reshape(batch * height * width, channels)
        )

        features = F.adaptive_avg_pool1d(
            features.unsqueeze(1),
            self.out_dim
        ).squeeze(1)

        return (
            features.reshape(batch, height, width, self.out_dim),
            (height, width)
        )


def group_col(df):
    for col in ("group_id", "group"):
        if col in df.columns:
            return col

    return "bottle_id"


# --------------------------------------------------------------------------- #
# FAISS: Exakte Nearest-Neighbor-Suche
# --------------------------------------------------------------------------- #

def import_faiss():
    """Lädt FAISS für Kalibrierung und Auswertung."""
    try:
        import faiss
    except ImportError as exc:
        raise SystemExit(
            "\nFEHLER: FAISS ist nicht installiert.\n\n"
            "Für Kalibrierung und Auswertung wird das Python-Paket "
            "'faiss-cpu' benötigt.\n"
            "Bitte installiere eine zu deiner Python- und Windows-Version "
            "passende FAISS-CPU-Version.\n\n"
            "Wenn die Installation unter Windows nicht funktioniert, "
            "kann FAISS alternativ über Conda oder WSL2 installiert werden.\n"
        ) from exc

    return faiss


def coreset_ratio(value):
    ratio = float(value)
    if not 0 < ratio <= 1:
        raise argparse.ArgumentTypeError("Der Coreset-Anteil muss in (0, 1] liegen.")
    return ratio


def representative_indices(features, ratio):
    """Blockweises k-Center-Greedy. Liefert Indizes in der Originalbank."""
    n, dim = features.shape
    target = max(1, int(np.ceil(n * ratio)))
    if target == n:
        return np.arange(n)

    # Fester Seed für reproduzierbare Projektion und gemischte Blöcke.
    rng = np.random.default_rng(42)
    order = rng.permutation(n)
    projection = None
    if dim > 32:
        projection = rng.standard_normal((dim, 32), dtype=np.float32) / np.sqrt(np.float32(32))

    # Den Zielanteil über die
    # kumulierte Blockgröße verteilen, damit die Gesamtzahl exakt stimmt.
    block_size = max(1024, (n + target - 1) // target)
    chosen = np.empty(target, dtype=np.intp)
    used = 0
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        limit = end * target // n
        indices = order[start:end]
        if limit == used:
            continue
        width = dim if projection is None else projection.shape[1]
        points = np.empty((len(indices), width), dtype=np.float32)
        for pos in range(0, len(indices), 1024):
            rows = features[indices[pos:pos + 1024]].astype(np.float32, copy=False)
            points[pos:pos + len(rows)] = rows if projection is None else rows @ projection

        offset = points - points.mean(axis=0)
        current = int(np.argmin(np.einsum("ij,ij->i", offset, offset)))
        nearest = np.full(len(points), np.inf, dtype=np.float32)
        while used < limit:
            chosen[used] = indices[current]
            used += 1
            if used < limit:
                offset = points - points[current]
                np.minimum(nearest, np.einsum("ij,ij->i", offset, offset), out=nearest)
                nearest[current] = -np.inf
                current = int(nearest.argmax())
    return chosen


def build_faiss_index(bank, faiss, add_chunk=65536):
    """
    Erstellt einen exakten FAISS-Index.

    Die Patch-Bank wird blockweise von float16 nach float32 konvertiert.
    Dadurch muss nicht die gesamte Bank gleichzeitig als zusätzliche
    float32-Kopie im Arbeitsspeicher liegen.

    IndexFlatL2 speichert die Vektoren intern als float32.
    """

    if len(bank) == 0:
        raise RuntimeError("Die Patch-Bank ist leer.")

    dim = bank.shape[1]

    index = faiss.IndexFlatL2(dim)

    for start in range(0, len(bank), add_chunk):

        end = min(start + add_chunk, len(bank))

        chunk = (
            bank[start:end]
            .float()
            .contiguous()
            .numpy()
        )

        index.add(chunk)

    return index


def faiss_nn_dist(query, index, device, reference_norms=None):
    """
    Berechnet die exakte nächste Nachbar-Distanz mit FAISS.

    FAISS IndexFlatL2 gibt quadrierte L2-Distanzen zurück.

    Daher:
        distance = sqrt(squared_distance)

    Das Ergebnis entspricht damit der bisherigen nn_dist-Funktion.

    Die Eingabe darf sich auf CPU oder CUDA befinden.
    FAISS selbst läuft auf der CPU.
    """

    query_np = (
        query.detach()
        .float()
        .cpu()
        .contiguous()
        .numpy()
    )

    distances_squared, neighbors = index.search(query_np, 1)

    distances = np.sqrt(
        np.maximum(distances_squared[:, 0], 0.0)
    ).astype(np.float32, copy=False)

    if reference_norms is not None:
        distances *= 100.0 / reference_norms[neighbors[:, 0]]

    return torch.from_numpy(distances).to(device)


# --------------------------------------------------------------------------- #
# build: Patch-Speicher ausschließlich aus guten trainval-Sequenzen
# --------------------------------------------------------------------------- #

def cmd_build(args):
    build_store(args)
    index = pd.read_csv(Path(args.inputs) / "index.csv")
    if args.train_folds is None:
        args.train_folds = sorted(
            int(fold) for fold in index.loc[index["split"] == "trainval", "fold"].unique()
        )
    get_calibration(args)


def build_store(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    inputs = Path(args.inputs)
    store = Path(args.store)

    (store / "shards").mkdir(
        parents=True,
        exist_ok=True
    )

    index = pd.read_csv(inputs / "index.csv")

    if not {"bottle_id", "label", "split"}.issubset(index.columns):
        raise SystemExit(
            "index.csv benötigt mindestens bottle_id, label und split."
        )

    # Absichtlich KEIN Testset:
    # Testdaten dürfen nicht in den Patch-Speicher.
    train_good = index[
        (index["split"] == "trainval") &
        (index["label"] == 0)
    ]

    if train_good.empty:
        raise SystemExit(
            "Keine guten trainval-Sequenzen in index.csv gefunden."
        )

    gcol = group_col(index)

    group_map = dict(
        zip(index.bottle_id, index[gcol])
    )

    manifest_path = store / "manifest.csv"
    info_path = store / "store.json"

    if args.rebuild:

        manifest = pd.DataFrame(columns=[
            "bottle_id",
            "group_id",
            "n_frames",
            "patches_per_frame",
            "dim"
        ])

        info = None

    else:

        manifest = (
            pd.read_csv(manifest_path)
            if manifest_path.exists()
            else pd.DataFrame(columns=[
                "bottle_id",
                "group_id",
                "n_frames",
                "patches_per_frame",
                "dim"
            ])
        )

        info = (
            json.loads(info_path.read_text())
            if info_path.exists()
            else None
        )

    if info is not None:
        validate_random_weights(info)

    done = set(
        manifest.bottle_id.astype(str)
    )

    extractor = FeatureExtractor(
        args.dim,
        args.random_weights
    ).to(device).eval()

    ds = BottleDataset(
        inputs,
        split="trainval",
        only_good=True,
        mode="frame",
        frame_stride=args.frame_stride
    )

    todo = [
        k
        for k, (row_i, _) in enumerate(ds.items)
        if str(ds.df.bottle_id.iloc[row_i]) not in done
    ]

    if not todo:

        print(
            "[trainval] Keine neuen guten Sequenzen zu speichern."
        )

        print(
            f"Store unverändert: {store} "
            f"({len(manifest)} Sequenzen)"
        )

        return

    print(
        f"[trainval] Verarbeite {len(todo)} Frames "
        f"aus guten Sequenzen."
    )

    current = {
        "id": None,
        "features": [],
        "phases": []
    }

    def flush():

        nonlocal manifest

        if current["id"] is None or not current["features"]:
            return

        bottle_id = str(current["id"])

        feats = np.stack(
            current["features"]
        ).astype(np.float16, copy=False)

        np.save(
            store / "shards" / f"{bottle_id}.npy",
            feats
        )

        np.save(
            store / "shards" / f"{bottle_id}_phase.npy",
            np.asarray(
                current["phases"],
                dtype=np.float32
            )
        )

        manifest = pd.concat(
            [
                manifest,
                pd.DataFrame([{
                    "bottle_id": bottle_id,
                    "group_id": group_map.get(
                        bottle_id,
                        bottle_id
                    ),
                    "n_frames": feats.shape[0],
                    "patches_per_frame": feats.shape[1],
                    "dim": feats.shape[2],
                }])
            ],
            ignore_index=True
        )

        manifest.to_csv(
            manifest_path,
            index=False
        )

        done.add(bottle_id)

        print(
            f"  gespeichert: {bottle_id}, "
            f"Shape={feats.shape}, "
            f"{feats.nbytes / 1e9:.2f} GB"
        )

        current["features"] = []
        current["phases"] = []

    for batch in DataLoader(
        Subset(ds, todo),
        batch_size=args.bs,
        num_workers=args.workers
    ):

        x = to_imagenet(
            batch["x"].to(device),
            ds.mean,
            ds.std
        )

        features, (height, width) = extractor(x)

        if info is None:

            info = {
                "backbone": "wide_resnet50_2",
                "weights": (
                    "random"
                    if args.random_weights
                    else "IMAGENET1K_V1"
                ),
                "layers": "layer2+layer3",
                "dim": args.dim,
                "random_weights": bool(args.random_weights),
                "random_weights_seed": RANDOM_WEIGHTS_SEED if args.random_weights else None,
                "input_hw": list(x.shape[-2:]),
                "grid_hw": [height, width],
                "frame_stride": args.frame_stride,
                "store_split": "trainval_only",
            }

            info_path.write_text(
                json.dumps(info, indent=2)
            )

        else:

            expected = (
                info["dim"],
                info["random_weights"],
                info["input_hw"],
                info["frame_stride"]
            )

            actual = (
                args.dim,
                bool(args.random_weights),
                list(x.shape[-2:]),
                args.frame_stride
            )

            if expected != actual:

                raise SystemExit(
                    "Der vorhandene Store hat andere Einstellungen "
                    "(dim, Gewichte, Bildgröße oder Stride). "
                    "Bitte neuen --store-Ordner wählen oder "
                    "mit --rebuild neu aufbauen."
                )

        features = (
            features.reshape(
                len(features),
                height * width,
                -1
            )
            .half()
            .cpu()
            .numpy()
        )

        for k in range(len(features)):

            bottle_id = str(
                batch["bottle_id"][k]
            )

            if bottle_id != current["id"]:

                flush()
                current["id"] = bottle_id

            current["features"].append(features[k])

            current["phases"].append(
                float(batch["phase"][k])
            )

    flush()

    print(
        f"\nStore fertig: {store} "
        f"({len(manifest)} gute trainval-Sequenzen)"
    )

    print(
        "Hinweis: Bereits gespeicherte Shards werden bei erneutem "
        "build übersprungen. Bei geänderten Eingabedaten bitte "
        "--rebuild verwenden."
    )


# --------------------------------------------------------------------------- #
# Patch-Bank laden
# --------------------------------------------------------------------------- #

def load_bank(store, shard_ids, center, halfwidth):
    """
    Lädt alle Patches aus dem Phasenfenster.

    Die Bank bleibt als float16-Tensor auf der CPU.
    Beim Aufbau des FAISS-Index werden die Vektoren blockweise
    nach float32 konvertiert.
    """

    parts = []

    for shard_id in shard_ids:

        phases = np.load(
            store / "shards" / f"{shard_id}_phase.npy"
        )

        selected = np.where(
            np.abs(phases - center) <= halfwidth
        )[0]

        if len(selected):

            arr = np.load(
                store / "shards" / f"{shard_id}.npy",
                mmap_mode="r"
            )

            selected_features = np.ascontiguousarray(
                arr[selected]
            )

            parts.append(
                torch.from_numpy(
                    selected_features
                ).reshape(-1, arr.shape[-1])
            )

    if not parts:

        raise RuntimeError(
            f"Keine Patches im Phasenfenster um "
            f"{center:.3f} (+-{halfwidth})."
        )

    bank = torch.cat(parts)

    return bank


# --------------------------------------------------------------------------- #
# Metriken
# --------------------------------------------------------------------------- #

def validate_random_weights(info):
    if info["random_weights"] and info.get("random_weights_seed") != RANDOM_WEIGHTS_SEED:
        raise SystemExit(
            "Dieser ältere Store enthält nicht reproduzierbare Zufallsgewichte. "
            "Bitte build --random-weights --rebuild ausführen."
        )


def add_classification_metrics(result, prefix, labels, predictions):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=bool)
    tp = int(np.sum((labels == 1) & predictions))
    fp = int(np.sum((labels == 0) & predictions))
    tn = int(np.sum((labels == 0) & ~predictions))
    fn = int(np.sum((labels == 1) & ~predictions))
    denominators = {
        "accuracy": (tp + tn, tp + tn + fp + fn),
        "precision": (tp, tp + fp),
        "recall": (tp, tp + fn),
        "f1": (2 * tp, 2 * tp + fp + fn),
        "fpr": (fp, fp + tn),
    }
    for name, (numerator, denominator) in denominators.items():
        result[f"{name}_{prefix}"] = numerator / denominator if denominator else None


def add_binary_metrics(result, prefix, labels, scores):

    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(labels)) < 2:
        return

    result[f"auroc_{prefix}"] = float(
        roc_auc_score(labels, scores)
    )

    result[f"ap_{prefix}"] = float(
        average_precision_score(labels, scores)
    )


def apply_frame_calibration(frames, reference):
    """Bewahrt den Rohwert und setzt den Entscheidungsscore vor der Aggregation."""
    result = frames.rename(columns={"score": "score_raw"})
    result["score"] = reference.transform(frames)
    return result


def aggregate_scores(frame_scores, topk):

    # Kennzahlen pro bottle_id
    sweep = (
        frame_scores.groupby("bottle_id")
        .agg(
            group_id=("group_id", "first"),
            label=("label", "first"),
            n_frames=("score", "size"),
            score_max=("score", "max"),
            score_topk=(
                "score",
                lambda values: values.nlargest(topk).mean()
            ),
        )
        .reset_index()
    )

    # Aggregation beider Scanrichtungen pro physischer Flasche
    group = (
        sweep.groupby("group_id")
        .agg(
            label=("label", "first"),
            n_sweeps=("bottle_id", "size"),
            score_max_mean_direction=("score_max", "mean"),
            score_max_max_direction=("score_max", "max"),
            score_topk_mean_direction=("score_topk", "mean"),
            score_topk_max_direction=("score_topk", "max"),
        )
        .reset_index()
    )

    return {
        "frame": (frame_scores, ("score",)),
        "sweep": (sweep, ("score_max", "score_topk")),
        "group": (group, (
            "score_max_mean_direction", "score_max_max_direction",
            "score_topk_mean_direction", "score_topk_max_direction",
        )),
    }


def evaluate(levels, thresholds):
    metrics = {}
    for level, (data, score_columns) in levels.items():
        for column in score_columns:
            prefix = f"{level}_{column}"
            threshold = thresholds[prefix]
            predictions = data[column] > threshold
            data[f"threshold_{column}"] = threshold
            data[f"prediction_{column}"] = predictions.astype(int)
            metrics[f"threshold_{prefix}"] = threshold
            add_binary_metrics(metrics, prefix, data["label"], data[column])
            add_classification_metrics(metrics, prefix, data["label"], predictions)
    return metrics


def get_calibration(args):
    inputs = Path(args.inputs).resolve()
    store = Path(args.store)
    settings = {
        "version": 2,
        "inputs": str(inputs),
        "train_folds": sorted(set(args.train_folds)),
        **{name: getattr(args, name) for name in (
            "phase_centers", "phase_halfwidth", "coreset_ratio", "frame_stride_eval",
            "sigma", "topk", "pixel_percent", "distance_mode", "phase_bins",
            "threshold_quantile", "calibration_fraction", "calibration_seed",
        )},
    }
    files = (
        inputs / "index.csv", inputs / "stats.json",
        store / "store.json", store / "manifest.csv",
    )
    if not all(path.is_file() for path in files):
        raise SystemExit("Eingabedaten oder Patch-Speicher fehlen. Bitte zuerst build ausführen.")

    settings["file_versions"] = [path.stat().st_mtime_ns for path in files]
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
    path = store / "calibration" / f"{key}.json"
    if path.is_file():
        calibration = json.loads(path.read_text())
    else:
        index = pd.read_csv(inputs / "index.csv")
        good = index[
            (index["split"] == "trainval") & (index["label"] == 0)
            & index["fold"].isin(args.train_folds)
            & (index["valid_end"] > index["valid_start"])
        ]
        groups = sorted(good[group_col(index)].astype(str).unique())
        if len(groups) < 2:
            raise SystemExit(
                "Zur Schwellenkalibrierung werden mindestens zwei gute "
                "Trainingsgruppen pro Trainings-Fold-Kombination benötigt."
            )
        count = min(len(groups) - 1, max(1, int(np.ceil(len(groups) * args.calibration_fraction))))
        rng = np.random.default_rng(args.calibration_seed)
        holdout = sorted(rng.choice(groups, size=count, replace=False).tolist())
        print(f"Kalibriere mit {count} zurückgehaltenen guten Trainingsgruppen.")
        frames, _ = score_frames(args, holdout, calibrating=True)
        reference = PhaseCalibration(args.phase_bins).fit(frames)
        levels = aggregate_scores(apply_frame_calibration(frames, reference), args.topk)
        calibration = {
            "settings": settings,
            "calibration_groups": holdout,
            "phase": reference.to_dict(),
            "thresholds": {
                f"{level}_{column}": float(data[column].quantile(args.threshold_quantile))
                for level, (data, columns) in levels.items()
                for column in columns
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
            json.dump(calibration, file, indent=2)
        Path(file.name).replace(path)

    print(f"Schwellen aus Trainingskalibrierung ({path}):")
    print(json.dumps(calibration["thresholds"], indent=2))
    return calibration


# --------------------------------------------------------------------------- #
# score: eine Fold-Kombination oder das Testset auswerten
# --------------------------------------------------------------------------- #

@torch.no_grad()
def score_frames(args, calibration_groups, *, calibrating=False, external_frames=None):
    faiss = import_faiss()

    if args.faiss_threads > 0:
        faiss.omp_set_num_threads(args.faiss_threads)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    inputs = Path(args.inputs)
    store = Path(args.store)
    info_path = store / "store.json"
    manifest_path = store / "manifest.csv"

    if not info_path.exists() or not manifest_path.exists():

        raise SystemExit(
            "Patch-Speicher fehlt. "
            "Bitte zuerst den Befehl 'build' ausführen."
        )

    info = json.loads(
        info_path.read_text()
    )

    validate_random_weights(info)

    manifest = pd.read_csv(
        manifest_path
    )

    index = pd.read_csv(
        inputs / "index.csv"
    )

    gcol = group_col(index)

    # ------------------------------------------------------------------ #
    # Split- und Fold-Prüfungen
    # ------------------------------------------------------------------ #

    if not calibrating and args.eval_split == "trainval":

        if args.eval_folds is None:

            raise SystemExit(
                "Für eval-split trainval muss "
                "--eval-folds angegeben werden."
            )

        if set(args.eval_folds) & set(args.train_folds):

            raise SystemExit(
                "Leakage: --eval-folds und --train-folds überlappen."
            )

    elif not calibrating and args.eval_folds is not None:

        raise SystemExit(
            "--eval-folds ist nur bei --eval-split trainval erlaubt."
        )

    if external_frames is None:
        ds_eval = BottleDataset(
            inputs,
            split="trainval" if calibrating else args.eval_split,
            folds=args.train_folds if calibrating else args.eval_folds,
            only_good=calibrating,
            mode="frame",
            frame_stride=args.frame_stride_eval
        )

        if calibrating:
            held_out = ds_eval.df[gcol].astype(str).isin(calibration_groups).to_numpy()
            ds_eval.items = [(row, frame) for row, frame in ds_eval.items if held_out[row]]
            eval_groups = set(ds_eval.df.loc[held_out, gcol].astype(str))
        else:
            eval_groups = set(ds_eval.df[gcol].astype(str))

        n_frames = ds_eval.df.n_frames.to_numpy()

        phases = np.array([
            t / n_frames[i]
            for i, t in ds_eval.items
        ])

        mean, std = ds_eval.mean, ds_eval.std
        sequence_count = len(ds_eval.df)
    else:
        ds_eval, phases, mean, std, sequence_count = external_frames
        eval_groups = set()  # Ein externes Bild hat keine Gruppe im Eingabeindex.

    if len(ds_eval) == 0:

        raise SystemExit(
            "Leeres Auswertungs-Dataset - Split/Folds prüfen."
        )

    if list(ds_eval[0]["x"].shape[-2:]) != info["input_hw"]:

        raise SystemExit(
            f"Bildgröße {list(ds_eval[0]['x'].shape[-2:])} "
            f"passt nicht zum Store {info['input_hw']}."
        )

    # ------------------------------------------------------------------ #
    # Trainingsbank und Leakage-Prüfung
    # ------------------------------------------------------------------ #

    bank_rows = index[
        (index.label == 0) &
        (index.split == "trainval") &
        (index.fold.isin(args.train_folds)) &
        (~index[gcol].astype(str).isin(calibration_groups))
    ]

    bank_groups = set(bank_rows[gcol].astype(str))

    training_groups = bank_groups
    if not calibrating:
        training_groups = bank_groups.union(calibration_groups)

    if training_groups & eval_groups:

        raise SystemExit(
            "Leakage: Eine Gruppe liegt gleichzeitig "
            "in Trainingsbank oder Kalibrierung und in der Auswertung."
        )

    missing = (
        set(bank_rows.bottle_id.astype(str))
        -
        set(manifest.bottle_id.astype(str))
    )

    if missing:

        example = sorted(missing)[0]

        raise SystemExit(
            f"{len(missing)} gute Trainingssequenzen fehlen "
            f"im Store (z. B. {example}). "
            "Bitte 'build' ausführen."
        )

    shard_ids = manifest[
        manifest.bottle_id.astype(str).isin(
            bank_rows.bottle_id.astype(str)
        )
    ].bottle_id.astype(str).tolist()

    if not shard_ids:

        raise SystemExit(
            "Keine Bank-Sequenzen für diese --train-folds."
        )

    # ------------------------------------------------------------------ #
    # Phasenzentren berechnen
    # ------------------------------------------------------------------ #

    num_centers = (
        1
        if args.phase_halfwidth >= 1
        else args.phase_centers
    )

    centers = (
        np.arange(num_centers) + 0.5
    ) / num_centers

    assignment = np.abs(
        phases[:, None] - centers[None, :]
    ).argmin(1)

    print(
        f"\nBank: {len(shard_ids)} Sequenzen "
        f"aus {len(bank_groups)} Gruppen"
    )

    print(
        f"Eval: {len(ds_eval)} Frames "
        f"aus {sequence_count} Sequenzen"
    )

    print(
        f"Phasenzentren: {num_centers}"
    )

    print(
        f"Device für Feature-Extraktion: {device}"
    )

    print(
        "Nearest-Neighbor-Suche: FAISS IndexFlatL2 (CPU, exakt)"
    )

    print(
        f"FAISS Threads: "
        f"{args.faiss_threads if args.faiss_threads > 0 else 'Standard'}"
    )

    # ------------------------------------------------------------------ #
    # Feature-Extractor vorbereiten
    # ------------------------------------------------------------------ #

    extractor = FeatureExtractor(
        info["dim"],
        info["random_weights"]
    ).to(device).eval()

    group_map = dict(
        zip(
            index.bottle_id.astype(str),
            index[gcol]
        )
    )

    rows = []
    saved_maps = {}

    # Gesamtzeitmessungen
    total_bank_load = 0.0
    total_index_build = 0.0
    total_data_loading = 0.0
    total_feature_extraction = 0.0
    total_nn_search = 0.0
    total_postprocessing = 0.0

    total_frames = 0
    total_query_patches = 0
    total_bank_patches = 0

    # ------------------------------------------------------------------ #
    # Jedes Phasenzentrum separat auswerten
    # ------------------------------------------------------------------ #

    for center_idx, center_value in enumerate(centers):

        center_frame_indices = np.flatnonzero(
            assignment == center_idx
        )

        if len(center_frame_indices) == 0:
            continue

        print("\n" + "=" * 72)

        print(
            f"Phasenzentrum {center_idx + 1}/{num_centers} "
            f"(Phase {center_value:.3f})"
        )

        print("=" * 72)

        center_start = time.perf_counter()

        # -------------------------------------------------------------- #
        # 1. Patch-Bank laden
        # -------------------------------------------------------------- #

        t0 = time.perf_counter()

        bank = load_bank(
            store,
            shard_ids,
            center_value,
            args.phase_halfwidth
        )

        bank_load_time = time.perf_counter() - t0

        # -------------------------------------------------------------- #
        # 2. FAISS-Index aufbauen
        # -------------------------------------------------------------- #

        t0 = time.perf_counter()

        if args.coreset_ratio < 1:
            original_count = len(bank)
            selected = representative_indices(bank.numpy(), args.coreset_ratio)
            bank = bank[torch.from_numpy(selected)]
            print(f"Coreset: {len(bank):,} von {original_count:,} Trainingspatches")

        faiss_index = build_faiss_index(
            bank,
            faiss,
            add_chunk=args.faiss_add_chunk
        )

        reference_norms = None
        if args.distance_mode == "relative":
            reference_norms = np.concatenate([
                np.linalg.norm(chunk.float().numpy(), axis=1)
                for chunk in bank.split(args.faiss_add_chunk)
            ]).clip(min=1e-8)

        index_build_time = time.perf_counter() - t0

        bank_patch_count = len(bank)

        total_bank_patches += bank_patch_count

        print(
            f"Patch-Bank:       {bank_patch_count:,} Patches"
        )

        print(
            f"FAISS-Index:      {faiss_index.ntotal:,} Vektoren"
        )

        # -------------------------------------------------------------- #
        # 3. Evaluierungsdaten für dieses Zentrum laden
        # -------------------------------------------------------------- #

        center_dataset = Subset(
            ds_eval,
            center_frame_indices.tolist()
        )

        loader = DataLoader(
            center_dataset,
            batch_size=args.bs,
            num_workers=args.workers
        )

        data_loading_time = 0.0
        feature_extraction_time = 0.0
        nn_search_time = 0.0
        postprocessing_time = 0.0

        center_frames = 0
        center_query_patches = 0

        iterator = iter(loader)

        # -------------------------------------------------------------- #
        # 4. Batches verarbeiten
        # -------------------------------------------------------------- #

        while True:

            # Zeit für Datenladen / DataLoader
            t0 = time.perf_counter()

            try:
                batch = next(iterator)

            except StopIteration:
                break

            data_loading_time += (
                time.perf_counter() - t0
            )

            # ---------------------------------------------------------- #
            # Feature-Extraktion
            # ---------------------------------------------------------- #

            sync_device(device)

            t0 = time.perf_counter()

            x = to_imagenet(
                batch["x"].to(device),
                mean,
                std
            )

            image_h, image_w = x.shape[-2:]

            features, (height, width) = extractor(x)

            sync_device(device)

            feature_extraction_time += (
                time.perf_counter() - t0
            )

            # ---------------------------------------------------------- #
            # Einzelne Frames auswerten
            # ---------------------------------------------------------- #

            for i in range(len(features)):

                query = features[i].reshape(
                    -1,
                    features.shape[-1]
                )

                center_query_patches += len(query)

                # ------------------------------------------------------ #
                # FAISS Nearest-Neighbor-Suche
                # ------------------------------------------------------ #

                sync_device(device)

                t0 = time.perf_counter()

                distances = faiss_nn_dist(
                    query,
                    faiss_index,
                    device,
                    reference_norms
                )

                sync_device(device)

                nn_search_time += (
                    time.perf_counter() - t0
                )

                distance = distances.reshape(
                    1,
                    1,
                    height,
                    width
                )

                # ------------------------------------------------------ #
                # Nachbearbeitung
                # ------------------------------------------------------ #

                t0 = time.perf_counter()

                anomaly_map = F.interpolate(
                    distance,
                    size=(image_h, image_w),
                    mode="bilinear",
                    align_corners=False
                )[0, 0]

                anomaly_map = gaussian_filter(
                    anomaly_map.cpu().numpy(),
                    sigma=args.sigma
                )

                bottle_id = str(
                    batch["bottle_id"][i]
                )

                phase_value = float(
                    batch["phase"][i]
                )

                pixels = anomaly_map.ravel()
                count = max(1, round(len(pixels) * args.pixel_percent / 100))
                score = np.partition(pixels, len(pixels) - count)[-count:].mean()

                rows.append({
                    "bottle_id": bottle_id,
                    "group_id": group_map.get(
                        bottle_id,
                        bottle_id
                    ),
                    "label": int(batch["label"][i]),
                    "direction": batch["direction"][i] if "direction" in index and "direction" in batch else "all",
                    "phase": phase_value,
                    "score": float(score),
                })

                if not calibrating and args.save_maps:

                    saved_maps.setdefault(
                        bottle_id,
                        []
                    ).append((
                        phase_value,
                        distance[0, 0].half().cpu().numpy()
                    ))

                postprocessing_time += (
                    time.perf_counter() - t0
                )

                center_frames += 1

        # -------------------------------------------------------------- #
        # 5. Zeiten dieses Phasenzentrums ausgeben
        # -------------------------------------------------------------- #

        center_total = time.perf_counter() - center_start

        total_bank_load += bank_load_time
        total_index_build += index_build_time
        total_data_loading += data_loading_time
        total_feature_extraction += feature_extraction_time
        total_nn_search += nn_search_time
        total_postprocessing += postprocessing_time

        total_frames += center_frames
        total_query_patches += center_query_patches

        print("\nZeitmessung für dieses Phasenzentrum:")

        print_timing(
            "Patch-Bank laden",
            bank_load_time,
            center_total
        )

        print_timing(
            "FAISS-Index aufbauen",
            index_build_time,
            center_total
        )

        print_timing(
            "Daten laden",
            data_loading_time,
            center_total
        )

        print_timing(
            "Feature-Extraktion",
            feature_extraction_time,
            center_total
        )

        print_timing(
            "Nearest-Neighbor-Suche",
            nn_search_time,
            center_total
        )

        print_timing(
            "Nachbearbeitung",
            postprocessing_time,
            center_total
        )

        print("-" * 60)

        print(
            f"    {'Gesamt':<30}"
            f"{format_time(center_total):>15}"
            f"  (100.0 %)"
        )

        print(
            f"    Verarbeitete Frames: {center_frames:,}"
        )

        print(
            f"    Query-Patches:       {center_query_patches:,}"
        )

        # Ressourcen für das nächste Zentrum freigeben
        del faiss_index
        del bank

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    # Gesamte Zeitmessung
    # ------------------------------------------------------------------ #

    total_processing_time = (
        total_bank_load
        + total_index_build
        + total_data_loading
        + total_feature_extraction
        + total_nn_search
        + total_postprocessing
    )

    print("\n" + "=" * 72)
    print("GESAMTE ZEITMESSUNG")
    print("=" * 72)

    print_timing(
        "Patch-Bank laden",
        total_bank_load,
        total_processing_time
    )

    print_timing(
        "FAISS-Index aufbauen",
        total_index_build,
        total_processing_time
    )

    print_timing(
        "Daten laden",
        total_data_loading,
        total_processing_time
    )

    print_timing(
        "Feature-Extraktion",
        total_feature_extraction,
        total_processing_time
    )

    print_timing(
        "Nearest-Neighbor-Suche",
        total_nn_search,
        total_processing_time
    )

    print_timing(
        "Nachbearbeitung",
        total_postprocessing,
        total_processing_time
    )

    print("-" * 60)

    print(
        f"    {'Gemessene Gesamtzeit':<30}"
        f"{format_time(total_processing_time):>15}"
        f"  (100.0 %)"
    )

    print(f"\nVerarbeitete Frames:       {total_frames:,}")
    print(f"Query-Patches insgesamt:   {total_query_patches:,}")
    print(f"Bank-Patches über Zentren: {total_bank_patches:,}")

    if total_query_patches > 0:

        print(
            "Durchschnittliche NN-Zeit pro Patch: "
            f"{total_nn_search / total_query_patches * 1000:.4f} ms"
        )

    # ------------------------------------------------------------------ #
    # Ergebnisse speichern
    # ------------------------------------------------------------------ #

    return pd.DataFrame(rows), saved_maps


def load_score_run(args):
    try:
        run = json.loads((args.run / "config.json").read_text())
        cal = json.loads((args.run / "calibration.json").read_text())
        settings = cal["settings"]
        inputs = args.inputs or Path(settings["inputs"])
        store = args.store or Path(run["store"])
        files = [inputs / "index.csv", inputs / "stats.json", store / "store.json", store / "manifest.csv"]
        if [path.stat().st_mtime_ns for path in files] != settings["file_versions"]:
            raise SystemExit("Index, Statistiken oder Patch-Store passen nicht mehr zur gespeicherten Kalibrierung.")
        prep = json.loads((inputs / "config.json").read_text())
        stats = json.loads((inputs / "stats.json").read_text())
        reference = (PhaseCalibration(0) if settings.get("version") == 1
                     else PhaseCalibration.from_dict(cal["phase"]))
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"Bild oder Dateien des früheren Score-Laufs nicht verwendbar: {exc}") from exc

    mean, std = float(stats["mean"]), max(float(stats["std"]), 1e-8)
    options = argparse.Namespace(**{
        **settings, "inputs": inputs, "store": store, "eval_split": "test", "eval_folds": None,
        "save_maps": False, "workers": 0, "bs": int(run.get("bs", 1)),
        "faiss_threads": int(run.get("faiss_threads", 0)),
        "faiss_add_chunk": int(run.get("faiss_add_chunk", 65536)),
    })
    return options, cal, prep, mean, std, reference


def cmd_score_image(args):
    """Bewertet ein externes Rohbild mit einer bestehenden Trainingsbank und Frame-Schwelle."""
    from Preprocessing import load_frame

    if args.frame_index >= args.n_frames:
        raise SystemExit("--frame-index muss zwischen 0 und --n-frames minus 1 liegen.")
    options, cal, prep, mean, std, reference = load_score_run(args)
    pixels = load_frame(args.image, prep["roi"], prep["out_size_width_height"], prep["channel"])
    threshold = cal["thresholds"]["frame_score"]
    phase = args.frame_index / args.n_frames
    sample = {
        "x": (torch.from_numpy(pixels).unsqueeze(0).float() / 255.0 - mean) / std,
        "bottle_id": str(args.image), "label": -1,
        "direction": args.direction, "phase": torch.tensor(phase, dtype=torch.float32),
    }
    frames, _ = score_frames(options, cal["calibration_groups"], external_frames=([sample], np.array([phase]), mean, std, 1))
    frame = apply_frame_calibration(frames, reference).iloc[0]
    print(json.dumps({
        "image": str(args.image), "direction": args.direction,
        "frame_index": args.frame_index, "n_frames": args.n_frames, "phase": phase,
        "score_raw": float(frame["score_raw"]), "score": float(frame["score"]),
        "threshold_score": threshold, "prediction_score": int(frame["score"] > threshold),
    }, indent=2, ensure_ascii=False))


class ExternalBottleFrames:
    def __init__(self, sequences, stride, mean, std):
        self.sequences = sequences
        self.mean = mean
        self.std = std
        self.items = [(direction, i) for direction, seq in sequences.items()
                      for i in range(0, len(seq), stride)]
        self.phases = np.array([i / len(sequences[d]) for d, i in self.items])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        direction, i = self.items[k]
        pixels = torch.from_numpy(self.sequences[direction][i]).unsqueeze(0).float() / 255.0
        return {"x": (pixels - self.mean) / self.std, "bottle_id": direction,
                "direction": direction, "label": -1,
                "phase": torch.tensor(self.phases[k], dtype=torch.float32)}


def cmd_score_bottle(args):
    """Prüft die beiden Fahrten eines neuen Flakons ohne Änderung am Trainingsindex."""
    from Preprocessing import load_sequence

    if args.forward.resolve() == args.backward.resolve():
        raise SystemExit("Hin- und Rückfahrt benötigen zwei unterschiedliche Ordner.")
    options, cal, prep, mean, std, reference = load_score_run(args)
    root = args.out or args.forward.resolve().parent / "PatchCore_Result"
    root.mkdir(parents=True, exist_ok=True)
    sequences = {}
    sources = {}
    for direction in ("forward", "backward"):
        folder = getattr(args, direction)
        if not folder.is_dir():
            raise SystemExit(f"Bildordner fehlt: {folder}")
        sequences[direction], sources[direction] = load_sequence(folder, prep["roi"], prep["out_size_width_height"], prep["channel"])
    data = ExternalBottleFrames(sequences, options.frame_stride_eval, mean, std)
    frames, _ = score_frames(options, cal["calibration_groups"],
                             external_frames=(data, data.phases, mean, std, 2))
    frames = apply_frame_calibration(frames, reference)
    frames["group_id"] = args.forward.resolve().parent.name
    frames["direction"] = frames["bottle_id"]
    frames["frame_index"] = [
        round(phase * len(sources[direction]))
        for direction, phase in zip(frames.direction, frames.phase)
    ]
    frames["source_file"] = [
        str(sources[row.direction][row.frame_index].resolve()) for row in frames.itertuples()
    ]
    frames["threshold_score"] = cal["thresholds"]["frame_score"]
    frames["prediction_score"] = (frames.score > frames.threshold_score).astype(int)
    frames = frames.sort_values(["direction", "frame_index"], ascending=[False, True])
    frames["in_decision"] = frames.groupby("direction").score.rank(
        method="first", ascending=False
    ) <= options.topk
    group, columns = aggregate_scores(frames, options.topk)["group"]
    results = {}
    for column in columns:
        value = float(group.iloc[0][column])
        threshold = cal["thresholds"]["group_" + column]
        results[column] = {"score": value, "threshold": threshold, "auffaellig": value > threshold}
    primary = results["score_topk_mean_direction"]
    summary = {"entscheidung": "auffällig" if primary["auffaellig"] else "gut",
                      "kriterium": "score_topk_mean_direction", "topk": options.topk,
                      "bewertete_frames": len(frames), "flakonscores": results, "run": str(args.run.resolve())}
    top = frames.nlargest(10, "score").copy()
    top.insert(0, "rank", range(1, len(top) + 1))
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "export"
        images = folder / "top10"
        images.mkdir(parents=True)
        for row in top.itertuples(index=False):
            source = Path(row.source_file)
            name = f"{row.rank:02d}_{row.direction}_{row.frame_index:04d}{source.suffix}"
            shutil.copyfile(source, images / name)
        frames.drop(columns="label").to_csv(folder / "frame_scores.csv", index=False)
        top.drop(columns="label").to_csv(folder / "top10_frames.csv", index=False)
        report = json.dumps(summary, indent=2, ensure_ascii=False)
        (folder / "result.json").write_text(report, encoding="utf-8")
        destination = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.rename(destination)
    print(f"Ergebnisse gespeichert unter: {destination.resolve()}")
    print(report)


def cmd_score(args):
    calibration = get_calibration(args)
    frame_df, saved_maps = score_frames(args, calibration["calibration_groups"])
    frame_df = apply_frame_calibration(frame_df, PhaseCalibration.from_dict(calibration["phase"]))
    levels = aggregate_scores(frame_df, args.topk)
    metrics = evaluate(levels, calibration["thresholds"])
    sweep_df = levels["sweep"][0]
    group_df = levels["group"][0]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2))

    frame_df.to_csv(
        out / "frame_scores.csv",
        index=False
    )

    sweep_df.to_csv(
        out / "bottle_scores.csv",
        index=False
    )

    group_df.to_csv(
        out / "group_scores.csv",
        index=False
    )

    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    (out / "config.json").write_text(
        json.dumps(
            {
                key: str(value)
                for key, value in vars(args).items()
            },
            indent=2
        )
    )

    # ------------------------------------------------------------------ #
    # Optionale Anomaly-Maps speichern
    # ------------------------------------------------------------------ #

    if args.save_maps:

        maps_dir = out / "maps"

        maps_dir.mkdir(
            exist_ok=True
        )

        for bottle_id, items in saved_maps.items():

            items.sort(
                key=lambda item: item[0]
            )

            np.savez_compressed(
                maps_dir / f"{bottle_id}.npz",
                phase=np.array([
                    phase
                    for phase, _ in items
                ]),
                maps=np.stack([
                    map_array
                    for _, map_array in items
                ])
            )

    # ------------------------------------------------------------------ #
    # Metriken ausgeben
    # ------------------------------------------------------------------ #

    print("\nSequenz-Scores nach Label:")

    print(
        sweep_df.groupby("label")[
            ["score_max", "score_topk"]
        ]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nSchwellenwerte und Auswertungsmetriken:")

    print(json.dumps(metrics, indent=2))

    print(f"\nErgebnisse gespeichert unter: {out}")


# --------------------------------------------------------------------------- #
# cv: alle Folds automatisch durchlaufen und OOF-Ergebnisse zusammenführen
# --------------------------------------------------------------------------- #

def cmd_cv(args):

    folds = list(args.folds)

    if len(folds) < 2 or len(set(folds)) != len(folds):

        raise SystemExit(
            "--folds muss mindestens zwei unterschiedliche Fold-IDs enthalten."
        )

    out_root = Path(args.out)

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    all_groups = []

    for eval_fold in folds:

        train_folds = [
            fold
            for fold in folds
            if fold != eval_fold
        ]

        fold_out = out_root / f"fold_{eval_fold}"

        print("\n" + "=" * 72)

        print(
            f"CV Fold {eval_fold}: "
            f"Training={train_folds}, "
            f"Evaluation={[eval_fold]}"
        )

        print("=" * 72)

        score_args = argparse.Namespace(**{
            **vars(args),
            "out": str(fold_out),
            "train_folds": train_folds,
            "eval_split": "trainval",
            "eval_folds": [eval_fold],
        })

        cmd_score(score_args)

        group_file = fold_out / "group_scores.csv"

        if not group_file.exists():

            raise SystemExit(
                f"Erwartete Fold-Ergebnisdatei fehlt: {group_file}"
            )

        fold_groups = pd.read_csv(
            group_file
        )

        fold_groups["eval_fold"] = eval_fold

        all_groups.append(fold_groups)

    # ------------------------------------------------------------------ #
    # Gepoolte Out-of-Fold-Ergebnisse
    # ------------------------------------------------------------------ #

    pooled = pd.concat(
        all_groups,
        ignore_index=True
    )

    pooled.to_csv(
        out_root / "oof_group_scores.csv",
        index=False
    )

    pooled_metrics = {}

    for score_col in (
        "score_max_mean_direction",
        "score_max_max_direction",
        "score_topk_mean_direction",
        "score_topk_max_direction",
    ):

        add_binary_metrics(
            pooled_metrics,
            f"group_{score_col}",
            pooled["label"],
            pooled[score_col]
        )
        add_classification_metrics(
            pooled_metrics, f"group_{score_col}", pooled["label"],
            pooled[f"prediction_{score_col}"],
        )

    (out_root / "oof_metrics.json").write_text(
        json.dumps(
            pooled_metrics,
            indent=2
        )
    )

    print("\n" + "=" * 72)

    print(
        "Gepoolte Out-of-Fold-Metriken "
        "über alle ausgewerteten Gruppen"
    )

    print(
        json.dumps(
            pooled_metrics,
            indent=2
        )
    )

    print(
        f"\nErgebnisse gespeichert unter: {out_root}"
    )

    print(
        "Hinweis: Gepoolte OOF-Metriken sind zusätzlich zu den "
        "Fold-Metriken zu betrachten. Da jeder Fold eine andere "
        "Trainingsbank besitzt, können die absoluten Score-Skalen "
        "zwischen Folds variieren."
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def bounded_float(lower, upper, *, inclusive=False):
    def parse(value):
        number = float(value)
        if not (lower <= number <= upper if inclusive else lower < number < upper):
            raise argparse.ArgumentTypeError(f"Wert außerhalb des Bereichs {lower} bis {upper}.")
        return number
    return parse


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Wert muss mindestens 1 sein.")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Wert muss mindestens 0 sein.")
    return number


def add_calibration_arguments(parser):
    parser.add_argument(
        "--phase-bins", type=nonnegative_int, default=10,
        help="Anzahl der Phasenabschnitte je Scanrichtung zur Kalibrierung des "
             "Frame-Scores an Gutflakons (Standard: 10, 0 = Rohscore verwenden).",
    )
    parser.add_argument(
        "--phase-centers",
        type=positive_int,
        default=20
    )

    parser.add_argument(
        "--phase-halfwidth",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--frame-stride-eval",
        type=positive_int,
        default=1
    )

    parser.add_argument(
        "--topk",
        type=positive_int,
        default=5
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=4.0
    )

    parser.add_argument(
        "--coreset-ratio", type=coreset_ratio, default=0.1,
        help="Anteil der Trainingspatches je Phasenfenster (1 = alle).",
    )
    parser.add_argument(
        "--pixel-percent", type=bounded_float(0, 100, inclusive=True), default=1.0,
        help="Prozent der stärksten Pixel je Anomaliekarte mitteln (0 = Maximum).",
    )
    parser.add_argument(
        "--distance-mode", choices=["relative", "absolute"], default="relative",
        help="Patch-Distanz relativ zur Merkmalsnorm des nächsten Referenzpatches oder absolut.",
    )
    parser.add_argument("--threshold-quantile", type=bounded_float(0, 1), default=0.95)
    parser.add_argument("--calibration-fraction", type=bounded_float(0, 1), default=0.2)
    parser.add_argument("--calibration-seed", type=positive_int, default=42)


def add_score_arguments(parser):

    parser.add_argument(
        "--inputs",
        required=True
    )

    parser.add_argument(
        "--store",
        required=True
    )

    parser.add_argument(
        "--out",
        required=True
    )

    parser.add_argument(
        "--train-folds",
        type=int,
        nargs="+",
        required=True
    )

    parser.add_argument(
        "--eval-split",
        default="trainval",
        choices=["trainval", "test"]
    )

    parser.add_argument(
        "--eval-folds",
        type=int,
        nargs="+",
        default=None
    )

    add_calibration_arguments(parser)

    parser.add_argument(
        "--bs",
        type=int,
        default=16
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--save-maps",
        action="store_true"
    )

    parser.add_argument(
        "--faiss-threads",
        type=int,
        default=0,
        help=(
            "Anzahl der FAISS-CPU-Threads. "
            "0 verwendet die FAISS-Standardeinstellung."
        )
    )

    parser.add_argument(
        "--faiss-add-chunk",
        type=positive_int,
        default=65536,
        help=(
            "Anzahl der Vektoren pro Block beim Aufbau "
            "des FAISS-Index."
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter
    )

    subparsers = parser.add_subparsers(
        dest="cmd",
        required=True
    )

    # ------------------------------------------------------------------ #
    # build
    # ------------------------------------------------------------------ #

    build = subparsers.add_parser(
        "build",
        help="Patch-Speicher aus guten trainval-Daten bauen"
    )

    build.add_argument(
        "--inputs",
        required=True
    )

    build.add_argument(
        "--store",
        required=True
    )

    build.add_argument(
        "--frame-stride",
        type=int,
        default=1
    )

    build.add_argument(
        "--dim",
        type=int,
        default=1024
    )

    build.add_argument(
        "--bs",
        type=int,
        default=16
    )

    build.add_argument(
        "--workers",
        type=int,
        default=4
    )

    build.add_argument(
        "--rebuild",
        action="store_true"
    )

    build.add_argument(
        "--random-weights",
        action="store_true"
    )

    build.add_argument("--train-folds", type=int, nargs="+")
    build.add_argument("--faiss-threads", type=int, default=0)
    build.add_argument("--faiss-add-chunk", type=positive_int, default=65536)
    add_calibration_arguments(build)

    build.set_defaults(
        func=cmd_build
    )

    # ------------------------------------------------------------------ #
    # score
    # ------------------------------------------------------------------ #

    score = subparsers.add_parser(
        "score",
        help="Eine Fold-Kombination oder Testdaten auswerten"
    )

    add_score_arguments(score)

    score.set_defaults(
        func=cmd_score
    )

    # ------------------------------------------------------------------ #
    # cv
    # ------------------------------------------------------------------ #

    cv = subparsers.add_parser(
        "cv",
        help="Automatische K-Fold-Cross-Validation"
    )

    cv.add_argument(
        "--inputs",
        required=True
    )

    cv.add_argument(
        "--store",
        required=True
    )

    cv.add_argument(
        "--out",
        required=True
    )

    cv.add_argument(
        "--folds",
        type=int,
        nargs="+",
        required=True
    )

    add_calibration_arguments(cv)

    cv.add_argument(
        "--bs",
        type=int,
        default=16
    )

    cv.add_argument(
        "--workers",
        type=int,
        default=4
    )

    cv.add_argument(
        "--save-maps",
        action="store_true"
    )

    cv.add_argument(
        "--faiss-threads",
        type=int,
        default=0
    )

    cv.add_argument(
        "--faiss-add-chunk",
        type=positive_int,
        default=65536
    )

    cv.set_defaults(
        func=cmd_cv
    )

    image = subparsers.add_parser("score-image", help="Ein Rohbild anhand eines früheren Score-Laufs prüfen")
    image.add_argument("--run", type=Path, required=True, help="Ergebnisordner mit config.json und calibration.json")
    image.add_argument("--image", type=Path, required=True, help="Pfad zum Rohbild")
    image.add_argument("--direction", choices=["forward", "backward"], required=True)
    image.add_argument("--frame-index", type=nonnegative_int, required=True, help="Index in Aufnahmereihenfolge ab 0")
    image.add_argument("--n-frames", type=positive_int, required=True, help="Gesamtzahl der Frames dieser Fahrt")
    image.add_argument("--store", type=Path, help="Pfad zum ursprünglichen Patch-Store, falls verschoben")
    image.add_argument("--inputs", type=Path, help="Pfad zu den ursprünglichen Preprocessing-Daten, falls verschoben")
    image.set_defaults(func=cmd_score_image)

    bottle = subparsers.add_parser("score-bottle", help="Neuen Flakon anhand beider Rohbildfahrten prüfen")
    bottle.add_argument("--run", type=Path, required=True, help="Ergebnisordner des kalibrierten Laufs")
    bottle.add_argument("--forward", type=Path, required=True, help="Rohbildordner der Hinfahrt")
    bottle.add_argument("--backward", type=Path, required=True, help="Rohbildordner der Rückfahrt")
    bottle.add_argument("--store", type=Path, help="Verschobener ursprünglicher Store")
    bottle.add_argument("--inputs", type=Path, help="Verschobene ursprüngliche Preprocessing-Daten")
    bottle.add_argument("--out", type=Path, help="Zielordner für datierte Ergebnisse (Standard: PatchCore_Result neben der Hinfahrt)")
    bottle.set_defaults(func=cmd_score_bottle)

    args = parser.parse_args()

    args.func(args)


if __name__ == "__main__":
    main()
