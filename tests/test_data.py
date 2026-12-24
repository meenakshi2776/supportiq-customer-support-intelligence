import pandas as pd
import pytest

from supportiq import config
from supportiq.data import download
from supportiq.data.clean import clean, link_groups, load_tickets


def raw_frame(rows):
    columns = [
        "tweet_id",
        "airline_sentiment",
        "airline_sentiment_confidence",
        "negativereason",
        "airline",
        "name",
        "text",
        "tweet_created",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_clean_removes_duplicates_and_keeps_the_surest_label():
    when = "2015-02-20 10:00:00 -0800"
    tickets, log = clean(
        raw_frame(
            [
                [1, "neutral", 0.4, None, "United", "ann", "@united where is my bag", when],
                [1, "negative", 0.9, "Lost Luggage", "United", "ann", "@united where is my bag", when],
                [2, "negative", 1.0, "Lost Luggage", "United", "ann", "@united WHERE is my bag", when],
                [3, "positive", 1.0, None, "Delta", "bob", "@delta great crew", when],
                [4, "neutral", 1.0, None, "Delta", "cat", "@delta 123", when],
            ]
        )
    )
    assert log["dropped_duplicate_ids"] == 1
    assert log["dropped_same_customer_same_text"] == 1
    assert log["dropped_no_words"] == 1
    assert sorted(tickets["sentiment"]) == ["Negative", "Positive"]
    assert "Baggage" in set(tickets["category"])


def test_clean_rejects_wrong_files():
    with pytest.raises(ValueError, match="missing columns"):
        clean(pd.DataFrame({"text": ["hello"]}))


def test_link_groups_joins_people_and_identical_messages():
    frame = pd.DataFrame({"name": ["a", "a", "b", "c"], "text": ["x", "y", "y", "z"]})
    groups = link_groups(frame, ["name", "text"])
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_download_rejects_a_changed_file(tmp_path):
    bad = tmp_path / "Tweets.csv"
    bad.write_text("not the dataset")
    with pytest.raises(download.DatasetError, match="checksum"):
        download.download(bad)


def test_shipped_tickets_are_complete_and_private():
    tickets = load_tickets()
    assert len(tickets) > 14_000
    assert tickets["ticket_id"].is_unique
    assert set(tickets["sentiment"]) == set(config.SENTIMENTS)
    assert set(tickets["priority"]) == set(config.PRIORITIES)
    assert not tickets["message"].str.contains(r"https?://|\w@\w+\.com", regex=True).any()
    assert not tickets["message"].str.contains("Cancelled Flightl|Late Flightr").any()
    assert not {"name", "tweet_id", "tweet_coord", "tweet_location"} & set(tickets.columns)


def test_jetblue_tickets_are_not_filed_under_delta():
    tickets = load_tickets()
    to_jetblue = tickets[tickets["message"].str.contains(r"^@jetblue\b", case=False)]
    assert len(to_jetblue) > 1_000
    assert "Delta" not in set(to_jetblue["airline"])
