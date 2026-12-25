import pytest

from supportiq import config
from supportiq.data import live
from supportiq.ml.predict import TicketAnalyser

real_fetch = live.fetch_feed


@pytest.fixture(scope="module")
def analyser():
    return TicketAnalyser.load()


def test_live_tickets_are_predicted_in_india_time(analyser):
    tickets = live.load_live_tickets(analyser)
    assert list(tickets["ticket_id"]) == ["L-00001", "L-00002"]
    assert list(tickets["sentiment"]) == ["Negative", "Positive"]
    assert str(tickets["created_at"][0]) == "2026-12-25 12:17:38"
    assert str(tickets["created_at"][1]) == "2026-12-26 01:40:00"


@pytest.mark.parametrize("content", [b"date,message\n", b"date,message\n2026-12-25 06:47:38,???\n"])
def test_nothing_approved_yet(analyser, feed, content):
    feed["content"] = content
    assert live.load_live_tickets(analyser) is None


@pytest.mark.parametrize("content", [b"<!DOCTYPE html><html><body>Sorry</body></html>", b"a,b\n1,2\n", b""])
def test_unexpected_answers_are_reported(analyser, feed, content):
    feed["content"] = content
    with pytest.raises(live.LiveFeedError, match="format"):
        live.load_live_tickets(analyser)


def test_long_sheets_keep_the_newest_rows(analyser, feed):
    rows = b"2026-01-01 00:00:00,lost bag\n" * config.MAX_UPLOAD_ROWS
    feed["content"] = b"date,message\n" + rows + b"2026-02-01 00:00:00,flight cancelled\n"
    tickets = live.load_live_tickets(analyser)
    assert len(tickets) == config.MAX_UPLOAD_ROWS
    assert tickets["message"].iloc[-1] == "flight cancelled"


def test_connection_problems_are_reported():
    with pytest.raises(live.LiveFeedError, match="did not answer"):
        real_fetch("http://127.0.0.1:9/")
