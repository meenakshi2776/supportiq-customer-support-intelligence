"""Findings written from the data on screen. Nothing here is fixed text about results."""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from supportiq import config
from supportiq.data.text import normalise


def overview_findings(tickets: pd.DataFrame) -> list[str]:
    complaints = tickets[tickets["sentiment"] == "Negative"]
    if complaints.empty:
        return ["No complaints in this selection."]
    findings = []

    named = complaints[complaints["category"] != config.UNSPECIFIED]["category"].value_counts()
    top_two = named.head(2)
    if len(top_two) == 2 and len(complaints) >= 10:
        findings.append(
            f"<strong>{top_two.index[0]}</strong> and <strong>{top_two.index[1].lower()}</strong> "
            f"make up {top_two.sum() / len(complaints):.0%} of complaints."
        )

    high = tickets[tickets["priority"] == "High"]
    if len(high):
        department = high["department"].value_counts()
        count = "1 ticket is" if len(high) == 1 else f"{len(high):,} tickets are"
        findings.append(
            f"<strong>{count} high priority.</strong>"
            + (
                f" {department.index[0]} would receive the most, with {department.iloc[0]:,}."
                if len(department) == 1 or department.iloc[0] > department.iloc[1]
                else ""
            )
        )
        # A rate from a handful of tickets says little, so small categories are skipped.
        sizeable = complaints[complaints["category"].isin(config.CATEGORIES)]
        sizeable = sizeable[sizeable.groupby("category")["category"].transform("size") >= 10]
        rate = sizeable.groupby("category")["priority"].agg(lambda p: (p == "High").mean())
        if len(rate) and rate.max() > 0:
            findings.append(
                f"<strong>{rate.idxmax()}</strong> complaints are the most likely to be high priority: "
                f"{rate.max():.0%} of them, against {len(high) / len(tickets):.0%} of all tickets."
            )

    if tickets["airline"].nunique() > 1:
        large = tickets.groupby("airline").filter(lambda g: len(g) >= config.MIN_AIRLINE_TICKETS)
        share = large.groupby("airline")["sentiment"].agg(lambda s: (s == "Negative").mean())
        findings.append(
            f"Negative share runs from {share.min():.0%} for {share.idxmin()} "
            f"to {share.max():.0%} for <strong>{share.idxmax()}</strong>."
        )
    else:
        praise = (tickets["sentiment"] == "Positive").mean()
        findings.append(f"{praise:.0%} of messages are praise or thanks.")
    return findings


def common_phrases(messages: pd.Series, limit: int = 12) -> pd.DataFrame:
    """Two-word phrases found in the most tickets."""
    filler = {
        "the",
        "to",
        "my",
        "you",
        "and",
        "in",
        "on",
        "for",
        "of",
        "is",
        "it",
        "your",
        "at",
        "with",
        "me",
        "was",
        "that",
        "this",
        "are",
        "have",
        "be",
        "we",
        "from",
        "but",
        "so",
        "just",
        "get",
        "an",
        "can",
        "do",
        "our",
        "they",
        "if",
        "or",
        "as",
        "has",
        "had",
        "been",
        "there",
        "im",
        "am",
        "will",
        "us",
        "its",
        "what",
        "when",
        "were",
        "would",
        "how",
        "why",
        "num",
        "amp",
        "not",
        "no",
        "out",
        "up",
        "all",
        "by",
        "about",
        "now",
        "ive",
        "could",
        "than",
        "then",
        "after",
        "because",
        "customer",
        "link",
        "did",
        "too",
        "who",
        "one",
        "any",
        "more",
        "being",
        "off",
        "them",
        "their",
        "still",
        "hour",
        "hours",
        "hrs",
        "hr",
        "min",
        "mins",
        "minutes",
    }
    # Service phrases that start with a filler word are still wanted.
    keep = {"customer service", "on hold", "hung up", "customer relations"}
    texts = messages.map(normalise)
    if len(texts) < 5:
        return pd.DataFrame(columns=["Phrase", "Tickets"])
    counter = CountVectorizer(ngram_range=(2, 2), binary=True, min_df=2)
    try:
        matrix = counter.fit_transform(texts)
    except ValueError:
        return pd.DataFrame(columns=["Phrase", "Tickets"])
    counts = pd.Series(matrix.sum(axis=0).A1, index=counter.get_feature_names_out())
    wanted = [p for p in counts.index if p in keep or not filler & set(p.split())]
    top = counts[wanted].sort_values(ascending=False).head(limit)
    return top.rename_axis("Phrase").reset_index(name="Tickets")
