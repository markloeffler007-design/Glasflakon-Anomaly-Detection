"""Gemeinsame Frame-, Sweep- und Flakonbewertung."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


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
