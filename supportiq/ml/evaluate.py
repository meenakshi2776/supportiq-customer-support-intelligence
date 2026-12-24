"""Metrics used in training, the app and the README."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def score_labels(y_true, y_pred, labels: list[str]) -> dict:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def macro_f1_interval(y_true, y_pred, groups, labels, rounds: int = 1000, seed: int = 42):
    """95% bootstrap interval, resampling whole customers rather than single tickets."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    _, codes = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(rounds):
        picked = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        scores.append(
            f1_score(y_true[picked], y_pred[picked], labels=labels, average="macro", zero_division=0)
        )
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def confidence_table(y_true, y_pred, confidence, edges=(0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """How often predictions are right at each confidence level, plus the average gap (ECE)."""
    correct = np.asarray(y_true) == np.asarray(y_pred)
    confidence = np.asarray(confidence)
    rows, gap = [], 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = (confidence > low) & (confidence <= high)
        if not inside.any():
            continue
        stated, actual = confidence[inside].mean(), correct[inside].mean()
        gap += inside.mean() * abs(stated - actual)
        rows.append(
            {
                "from": low,
                "to": high,
                "tickets": int(inside.sum()),
                "mean_confidence": float(stated),
                "accuracy": float(actual),
            }
        )
    return {"bins": rows, "expected_calibration_error": float(gap)}
