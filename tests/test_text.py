import pytest

from supportiq.data.text import has_words, mask_personal_data, normalise, repair_text


@pytest.mark.parametrize(
    ("damaged", "expected"),
    [
        ("you Cancelled Flightled my flight", "you cancelled my flight"),
        ("Cancelled Flighted flights", "canceled flights"),
        ("arrived Late Flightr than planned", "arrived later than planned"),
        ("free chocoLate Flight", "free chocolate"),
        ("reFlight Booking Problems online", "rebooking online"),
        ("tone &amp;amp; language &gt; rude", "tone & language > rude"),
    ],
)
def test_repair_restores_original_wording(damaged, expected):
    assert repair_text(damaged) == expected


def test_personal_data_is_masked():
    masked = mask_personal_data(
        "@united @janedoe call me at 555-123-4567 or jane@example.com, conf # ABC123 http://t.co/x"
    )
    for secret in ("janedoe", "555-123", "jane@", "ABC123", "t.co"):
        assert secret not in masked
    assert "@united" in masked and "@customer" in masked


def test_ordinary_words_are_not_taken_for_references():
    assert mask_personal_data("the booking system failed") == "the booking system failed"


def test_normalise_drops_airline_names_and_keeps_negation():
    text = normalise("@JetBlue DON'T fly United!! 3 hours #neveragain http://x.co")
    assert "jetblue" not in text and "united" not in text and "http" not in text
    assert "dont" in text and "num hours" in text and "neveragain" in text


def test_normalise_is_stable():
    once = normalise("@united Soooo late, 45 mins & counting")
    assert normalise(once) == once


@pytest.mark.parametrize("text", ["", "   ", "12345", "!!!", "@united", "http://t.co/abc", "😡😡"])
def test_has_words_rejects_empty_content(text):
    assert not has_words(text)
