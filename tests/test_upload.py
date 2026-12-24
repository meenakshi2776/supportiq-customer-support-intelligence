import pandas as pd
import pytest

from supportiq import config
from supportiq.data.upload import (
    UploadError,
    build_tickets,
    guess_date_column,
    guess_message_column,
    parse_dates,
    read_csv,
)
from supportiq.ml.predict import TicketAnalyser


@pytest.fixture(scope="module")
def analyser():
    return TicketAnalyser.load()


@pytest.mark.parametrize(
    "content",
    [
        b'id,message\n1,"Hello, where is my bag?"\n',
        b"id;message\n1;Hello, where is my bag?\n",
        b"id\tmessage\n1\tHello, where is my bag?\n",
        '\ufeffid,message\n1,"Hello, where is my bag?"\n'.encode(),
    ],
)
def test_common_csv_formats(content):
    table = read_csv(content)
    assert list(table.columns) == ["id", "message"]
    assert table["message"][0] == "Hello, where is my bag?"


def test_windows_encoding_is_read():
    assert read_csv("message\nCafé was closed\n".encode("cp1252"))["message"][0] == "Café was closed"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"", "empty"),
        (b"message\n", "no tickets"),
        (b"PK\x03\x04\x00\x00", "Excel"),
        (b"id,message\n1,one,two,three\n2,a\n3,a,b,c,d,e\n", "double quotes"),
        (b"message\n" + b"lost bag\n" * (config.MAX_UPLOAD_ROWS + 1), "Split"),
    ],
)
def test_bad_files_are_explained(content, expected):
    with pytest.raises(UploadError, match=expected):
        read_csv(content)


def test_columns_are_guessed():
    table = pd.DataFrame({"Ticket ID": ["1"], "Created At": ["x"], "Customer Message": ["hello there"]})
    assert guess_message_column(table) == "Customer Message"
    assert guess_date_column(pd.DataFrame({"order date": ["x"], "b": ["y"]})) == "order date"
    assert guess_message_column(pd.DataFrame({"a": ["1"], "b": ["a much longer value"]})) == "b"


def test_dates_follow_the_chosen_order():
    values = pd.Series(["03/04/2026", "2026-04-03 10:00", "not a date", None])
    assert list(parse_dates(values, True).dt.month.dropna()) == [4, 4]
    assert list(parse_dates(values, False).dt.month.dropna()) == [3, 4]


def test_tickets_are_predicted_masked_and_counted(analyser):
    table = pd.DataFrame(
        {
            "message": [
                "You lost my bag, call 555-123-4567 or jane@example.com",
                "",
                "12345",
                "word " * 1000,
                "Thank you, wonderful crew!",
            ],
            "date": ["2026-12-01", "", "", "", "?"],
        }
    )
    tickets, summary = build_tickets(table, analyser, "message", "date")
    assert summary == {
        "rows": 5,
        "tickets": 2,
        "too_long": 1,
        "no_text": 2,
        "dates_missing": 1,
        "has_dates": True,
    }
    assert list(tickets["sentiment"]) == ["Negative", "Positive"]
    assert tickets["category"][0] == "Baggage"
    assert "555" not in tickets["message"][0] and "jane" not in tickets["message"][0]


def test_batch_matches_single_predictions(analyser):
    messages = ["Where is my bag?", "Flight cancelled again, awful", "Lovely crew, thanks"]
    for message, batch in zip(messages, analyser.analyse_many(messages), strict=True):
        single = analyser.analyse(message)
        assert single.sentiment_scores == pytest.approx(batch.sentiment_scores)
        assert (single.category, single.priority) == (batch.category, batch.priority)


def test_column_without_text_is_refused(analyser):
    with pytest.raises(UploadError, match="another column"):
        build_tickets(pd.DataFrame({"id": ["1", "2"]}), analyser, "id")
