"""Checks on the saved models, including that the published scores can be reproduced."""

import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from supportiq import config
from supportiq.data.clean import load_tickets
from supportiq.data.text import normalise
from supportiq.ml.evaluate import confidence_table, score_labels
from supportiq.ml.predict import InvalidMessage, ModelUnavailable, TicketAnalyser
from supportiq.ml.train import group_split


@pytest.fixture(scope="module")
def analyser():
    return TicketAnalyser.load()


@pytest.fixture(scope="module")
def tickets():
    return load_tickets()


def test_no_customer_is_in_both_train_and_test(tickets):
    train, test = group_split(tickets["sentiment"], tickets["group"])
    assert not set(tickets["group"].iloc[train]) & set(tickets["group"].iloc[test])
    texts = tickets["message"].map(normalise)
    assert not set(texts.iloc[train]) & set(texts.iloc[test])


@pytest.mark.parametrize("target", ["sentiment", "category"])
def test_saved_model_reproduces_published_score(analyser, tickets, target):
    report = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))[target]
    if target == "category":
        tickets = tickets[tickets["category"].isin(config.CATEGORIES)]
    _, test = group_split(tickets[target], tickets["group"])
    part = tickets.iloc[test]
    model = getattr(analyser, f"{target}_model")
    predicted = model.predict(part["message"].map(normalise))
    score = f1_score(part[target], predicted, average="macro")
    assert len(part) == report["test_rows"]
    assert score == pytest.approx(report["test"]["macro_f1"], abs=1e-3)


@pytest.mark.parametrize(
    ("message", "sentiment", "category"),
    [
        ("You lost my luggage and nobody will help", "Negative", "Baggage"),
        ("My flight was cancelled again, this is awful", "Negative", "Flight cancellation"),
        ("Delayed 4 hours on the tarmac, worst airline ever", "Negative", "Flight delay"),
        ("Thank you so much, the crew were amazing", "Positive", config.NO_COMPLAINT),
    ],
)
def test_clear_messages(analyser, message, sentiment, category):
    result = analyser.analyse(message)
    assert (result.sentiment, result.category) == (sentiment, category)


def test_probabilities_add_up(analyser):
    result = analyser.analyse("Where is my bag?")
    assert sum(result.sentiment_scores.values()) == pytest.approx(1)
    assert sum(result.category_scores.values()) == pytest.approx(1)


@pytest.mark.parametrize("message", ["", "   ", "12345 !!!", "😡", None, "a " * 2000])
def test_invalid_messages_are_refused(analyser, message):
    with pytest.raises(InvalidMessage):
        analyser.analyse(message)


def test_gibberish_is_reported_as_unknown(analyser):
    assert analyser.analyse("zxqv wplk grmf").known_words == 0


def test_word_influence_covers_every_word(analyser):
    message = "The agent was rude and my bag is lost"
    words = analyser.word_influence(message)
    assert [word for word, _ in words] == message.split()
    assert max(words, key=lambda item: item[1])[1] > 0


def test_missing_model_gives_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SENTIMENT_MODEL_PATH", tmp_path / "none.joblib")
    with pytest.raises(ModelUnavailable, match="pipeline"):
        TicketAnalyser.load()


def test_metrics_on_a_known_case():
    result = score_labels(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["confusion_matrix"] == [[1, 1], [0, 1]]
    table = confidence_table(["a", "b"], ["a", "a"], np.array([0.95, 0.95]))
    assert table["expected_calibration_error"] == pytest.approx(0.45)
