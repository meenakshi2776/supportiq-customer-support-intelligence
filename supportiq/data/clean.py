"""Turn the raw export into the ticket table used by the models and the app."""

import json

import pandas as pd

from supportiq import config
from supportiq.data.text import has_words, mask_personal_data, normalise, repair_text
from supportiq.ml.priority import score_priority

REQUIRED = {
    "tweet_id",
    "airline_sentiment",
    "airline_sentiment_confidence",
    "negativereason",
    "airline",
    "name",
    "text",
    "tweet_created",
}


def link_groups(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Give rows that share a value in any column the same group number.

    Used so one customer, or one identical message, never sits in both the
    training and the test data.
    """
    parent = list(range(len(frame)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in columns:
        first_seen: dict = {}
        for i, value in enumerate(frame[column]):
            if value in first_seen:
                parent[find(i)] = find(first_seen[value])
            else:
                first_seen[value] = i
    roots = pd.Series([find(i) for i in range(len(frame))], index=frame.index)
    return pd.Series(pd.factorize(roots)[0], index=frame.index)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (tickets, log of what each step removed)."""
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    log = {"raw_rows": len(raw)}
    df = raw.dropna(subset=["text", "airline_sentiment", "tweet_created"]).copy()
    log["dropped_missing_text_or_label"] = log["raw_rows"] - len(df)

    # The same tweet was sometimes labelled twice. Keep the more confident label.
    before = len(df)
    df = df.sort_values("airline_sentiment_confidence", ascending=False, kind="stable")
    df = df.drop_duplicates("tweet_id")
    log["dropped_duplicate_ids"] = before - len(df)

    repaired = df["text"].map(repair_text)
    log["messages_repaired"] = int(
        df["text"].str.contains("Cancelled Flight|Late Flight|Flight Booking Problems").sum()
    )
    df["message"] = repaired.map(mask_personal_data)
    df["normalised"] = df["message"].map(normalise)

    before = len(df)
    df = df[df["message"].map(has_words)]
    log["dropped_no_words"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(["name", "normalised"])
    log["dropped_same_customer_same_text"] = before - len(df)

    df["created_at"] = (
        pd.to_datetime(df["tweet_created"], utc=True)
        .dt.tz_convert("America/Los_Angeles")
        .dt.tz_localize(None)
    )
    # The source files tweets sent to @JetBlue under "Delta". The handle decides.
    mislabelled = df["airline"].eq("Delta") & df["message"].str.contains(r"@jetblue\b", case=False)
    df.loc[mislabelled, "airline"] = "JetBlue"
    log["airline_corrected_to_jetblue"] = int(mislabelled.sum())
    df["sentiment"] = df["airline_sentiment"].str.capitalize()
    df["sentiment_label_confidence"] = df["airline_sentiment_confidence"].round(3)
    df["category"] = df["negativereason"].map(config.CATEGORY_MAP)
    is_negative = df["sentiment"] == "Negative"
    df.loc[~is_negative, "category"] = config.NO_COMPLAINT
    df["category"] = df["category"].fillna(config.UNSPECIFIED)

    df = df.sort_values(["created_at", "tweet_id"]).reset_index(drop=True)
    df["group"] = link_groups(df, ["name", "normalised"])
    df["ticket_id"] = [f"T-{i:05d}" for i in range(1, len(df) + 1)]

    priority = [
        score_priority(m, s, c)
        for m, s, c in zip(df["message"], df["sentiment"], df["category"], strict=True)
    ]
    df["priority"] = [p.level for p in priority]
    df["priority_score"] = [p.score for p in priority]
    df["department"] = [
        "Customer Care" if s == "Neutral" else config.DEPARTMENTS[c]
        for s, c in zip(df["sentiment"], df["category"], strict=True)
    ]
    log["final_rows"] = len(df)
    log["customer_groups"] = int(df["group"].nunique())

    # Account names, tweet ids, coordinates and locations are left out on purpose.
    columns = [
        "ticket_id",
        "created_at",
        "airline",
        "message",
        "sentiment",
        "sentiment_label_confidence",
        "category",
        "priority",
        "priority_score",
        "department",
        "group",
    ]
    return df[columns], log


def load_tickets() -> pd.DataFrame:
    """Read the processed ticket table."""
    if not config.TICKETS_PATH.exists():
        raise FileNotFoundError(
            f"{config.TICKETS_PATH} is missing. Run `python -m supportiq.pipeline` to build it."
        )
    return pd.read_csv(config.TICKETS_PATH, parse_dates=["created_at"])


def save_log(log: dict) -> None:
    config.REPORT_DIR.mkdir(exist_ok=True)
    (config.REPORT_DIR / "cleaning.json").write_text(json.dumps(log, indent=2) + "\n")
