"""Feature extraction."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def word_features() -> TfidfVectorizer:
    """Single words and word pairs. Stop words stay in, so "not good" survives."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)


def word_and_character_features() -> FeatureUnion:
    """Adds 2-5 letter pieces, which cope better with typos and hashtags."""
    return FeatureUnion(
        [
            ("word", word_features()),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=5,
                    max_features=60_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
