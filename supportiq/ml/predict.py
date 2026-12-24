"""Prediction service used by the app."""

import re
from dataclasses import dataclass

import joblib

from supportiq import config
from supportiq.data.text import has_words, normalise
from supportiq.ml.priority import Priority, score_priority

GENERAL_ENQUIRY = "General enquiry"


class InvalidMessage(ValueError):
    """The message cannot be analysed. The text explains how to fix it."""


class ModelUnavailable(RuntimeError):
    """A model file is missing or cannot be loaded."""


@dataclass(frozen=True)
class Prediction:
    sentiment: str
    sentiment_scores: dict[str, float]
    category: str
    category_scores: dict[str, float]
    department: str
    priority: Priority
    needs_review: bool
    tone: str  # sentiment used for the priority rules
    known_words: int

    @property
    def sentiment_confidence(self) -> float:
        return self.sentiment_scores[self.sentiment]

    @property
    def category_confidence(self) -> float:
        return max(self.category_scores.values())


def validate(message: str) -> str:
    """Return a trimmed message or raise InvalidMessage."""
    if not isinstance(message, str) or not message.strip():
        raise InvalidMessage("Enter a customer message to analyse.")
    message = message.strip()
    if len(message) > config.MAX_MESSAGE_CHARS:
        raise InvalidMessage(
            f"The message has {len(message):,} characters. "
            f"Shorten it to {config.MAX_MESSAGE_CHARS:,} or fewer."
        )
    if not has_words(message):
        raise InvalidMessage("The message has no words to analyse. Add a sentence in English.")
    return message


class TicketAnalyser:
    """Loads the saved models once and scores messages."""

    def __init__(self, sentiment_model, category_model):
        self.sentiment_model = sentiment_model
        self.category_model = category_model
        features = sentiment_model.calibrated_classifiers_[0].estimator.named_steps["features"]
        word = dict(features.transformer_list)["word"] if hasattr(features, "transformer_list") else features
        self._word_analyser = re.compile(word.token_pattern)
        self._vocabulary = word.vocabulary_

    @classmethod
    def load(cls) -> "TicketAnalyser":
        try:
            return cls(joblib.load(config.SENTIMENT_MODEL_PATH), joblib.load(config.CATEGORY_MODEL_PATH))
        except FileNotFoundError as error:
            raise ModelUnavailable("Model files are missing. Run `python -m supportiq.pipeline`.") from error
        except (AttributeError, ImportError, ValueError, KeyError) as error:
            raise ModelUnavailable(
                "Model files do not match the installed scikit-learn version. "
                "Install requirements.txt or run `python -m supportiq.pipeline`."
            ) from error

    def analyse(self, message: str) -> Prediction:
        return self.analyse_many([validate(message)])[0]

    def analyse_many(self, messages: list[str]) -> list[Prediction]:
        """Score messages in one pass. They must already be validated."""
        texts = [normalise(message) for message in messages]
        sentiment = self._scores(self.sentiment_model, texts)
        category = self._scores(self.category_model, texts)
        return [self._combine(*row) for row in zip(messages, texts, sentiment, category, strict=True)]

    def _combine(
        self, message: str, text: str, sentiment_scores: dict[str, float], category_scores: dict[str, float]
    ) -> Prediction:
        sentiment = max(sentiment_scores, key=sentiment_scores.get)
        topic = max(category_scores, key=category_scores.get)
        topic_is_clear = category_scores[topic] >= config.REVIEW_THRESHOLD
        tokens = set(self._word_analyser.findall(text)) - {"num"}

        # The category model has only seen complaints, so it decides alone only
        # for negative messages. Neutral ones need a clear topic.
        if sentiment == "Negative":
            category, department = topic, config.DEPARTMENTS[topic]
        elif sentiment == "Neutral":
            category = topic if topic_is_clear else GENERAL_ENQUIRY
            department = config.DEPARTMENTS[topic] if topic_is_clear else "Customer Care"
        else:
            category, department = config.NO_COMPLAINT, config.DEPARTMENTS[config.NO_COMPLAINT]

        # Unsure praise is scored like a neutral message so safety terms still count.
        unsure = sentiment_scores[sentiment] < config.REVIEW_THRESHOLD + 0.1
        tone = "Neutral" if sentiment == "Positive" and unsure else sentiment

        return Prediction(
            sentiment=sentiment,
            sentiment_scores=sentiment_scores,
            category=category,
            category_scores=category_scores,
            department=department,
            priority=score_priority(message, tone, category),
            needs_review=sentiment_scores[sentiment] < config.REVIEW_THRESHOLD
            or (sentiment == "Negative" and not topic_is_clear),
            tone=tone,
            known_words=len(tokens & self._vocabulary.keys()),
        )

    def word_influence(self, message: str, target: str = "sentiment", limit: int = 60):
        """How much each word supports the predicted label.

        Each word is removed in turn and the drop in the label's probability is
        recorded. Returns [(word, change)], in message order.
        """
        words = validate(message).split()
        model = self.sentiment_model if target == "sentiment" else self.category_model
        variants = [" ".join(words[:i] + words[i + 1 :]) for i in range(min(len(words), limit))]
        scores = model.predict_proba([normalise(t) for t in [" ".join(words), *variants]])
        winner = scores[0].argmax()
        change = scores[0, winner] - scores[1:, winner]
        return list(zip(words, [float(c) for c in change] + [0.0] * len(words), strict=False))

    @staticmethod
    def _scores(model, texts: list[str]) -> list[dict[str, float]]:
        labels = [str(label) for label in model.classes_]
        return [dict(zip(labels, map(float, row), strict=True)) for row in model.predict_proba(texts)]
