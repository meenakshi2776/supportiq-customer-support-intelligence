"""Exploratory analysis. Writes the numbers quoted in the README and the app."""

import pandas as pd

from supportiq import config


def summarise(tickets: pd.DataFrame, raw: pd.DataFrame) -> dict:
    complaints = tickets[tickets["sentiment"] == "Negative"]
    length = tickets["message"].str.len()
    first_day = tickets.groupby("airline")["created_at"].quantile(0.01).dt.strftime("%Y-%m-%d")
    return {
        "raw_rows": len(raw),
        "missing_share_raw": raw.isna().mean().round(4).to_dict(),
        "tickets": len(tickets),
        "period": [str(tickets["created_at"].min()), str(tickets["created_at"].max())],
        "sentiment": tickets["sentiment"].value_counts().to_dict(),
        "category": complaints["category"].value_counts().to_dict(),
        "priority": tickets["priority"].value_counts().to_dict(),
        "airline": tickets["airline"].value_counts().to_dict(),
        "negative_share_by_airline": tickets.assign(n=tickets["sentiment"].eq("Negative"))
        .groupby("airline")["n"]
        .mean()
        .round(4)
        .to_dict(),
        "coverage_starts": first_day.to_dict(),
        "message_length": {
            s: round(float(length[tickets["sentiment"] == s].median()), 1) for s in config.SENTIMENTS
        },
        "full_label_agreement_share": round(float(tickets["sentiment_label_confidence"].ge(0.999).mean()), 4),
    }
