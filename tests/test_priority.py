from supportiq.ml.priority import score_priority


def test_calm_question_is_low():
    result = score_priority("Do you fly to Denver?", "Neutral", "General enquiry")
    assert (result.level, result.score, result.reasons) == ("Low", 0, [])


def test_stranded_and_unresolved_is_high():
    result = score_priority(
        "Flight cancelled, stranded overnight and on hold for 3 hours",
        "Negative",
        "Flight cancellation",
    )
    assert result.level == "High"
    assert result.score == sum(points for _, points in result.reasons)


def test_safety_term_lifts_a_neutral_message():
    assert score_priority("My son has a peanut allergy", "Neutral", "General enquiry").level == "Medium"


def test_praise_never_scores():
    assert score_priority("Thanks for the wheelchair help today", "Positive", "No complaint").score == 0


def test_signal_counts_once():
    once = score_priority("refund", "Negative", "Baggage").score
    assert score_priority("refund refund refund", "Negative", "Baggage").score == once
