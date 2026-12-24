"""Error analysis on the held-out tickets."""

import pandas as pd

from supportiq.ml.evaluate import score_labels


def top_confusions(y_true, y_pred, limit: int = 6) -> list[dict]:
    pairs = pd.DataFrame({"actual": list(y_true), "predicted": list(y_pred)})
    totals = pairs["actual"].value_counts()
    wrong = pairs[pairs["actual"] != pairs["predicted"]].value_counts().head(limit)
    return [
        {
            "actual": actual,
            "predicted": predicted,
            "tickets": int(count),
            "share_of_actual": float(count / totals[actual]),
        }
        for (actual, predicted), count in wrong.items()
    ]


def by_annotator_agreement(y_true, y_pred, agreement, labels) -> list[dict]:
    """Do the models fail where the human labellers also disagreed?"""
    frame = pd.DataFrame({"y": list(y_true), "p": list(y_pred), "a": list(agreement)})
    frame["band"] = frame["a"].ge(0.999).map({True: "Labellers agreed fully", False: "Labellers disagreed"})
    return [
        {
            "group": band,
            "tickets": len(part),
            **{k: score_labels(part["y"], part["p"], labels)[k] for k in ("accuracy", "macro_f1")},
        }
        for band, part in frame.groupby("band")
    ]


def confident_mistakes(tickets: pd.DataFrame, y_true, y_pred, confidence, limit=8) -> list[dict]:
    frame = pd.DataFrame(
        {
            "ticket_id": tickets["ticket_id"].to_numpy(),
            "message": tickets["message"].to_numpy(),
            "actual": list(y_true),
            "predicted": list(y_pred),
            "confidence": list(confidence),
        }
    )
    wrong = frame[frame["actual"] != frame["predicted"]]
    return wrong.nlargest(limit, "confidence").round({"confidence": 3}).to_dict("records")
