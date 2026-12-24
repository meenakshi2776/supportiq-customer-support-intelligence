"""Model selection, tuning, calibration and evaluation for one text classifier."""

import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from supportiq import config
from supportiq.ml.evaluate import confidence_table, macro_f1_interval, score_labels
from supportiq.ml.features import word_and_character_features, word_features


def group_split(y: pd.Series, groups: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """80/20 split that keeps class shares and never divides a customer."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    return next(folds.split(np.zeros(len(y)), y, groups))


def candidates() -> dict[str, tuple[Pipeline, dict]]:
    """Each model family with the settings to search."""

    def pipe(model) -> Pipeline:
        return Pipeline([("features", word_features()), ("model", model)])

    features = [word_features(), word_and_character_features()]
    seed = config.SEED
    return {
        "Majority class baseline": (pipe(DummyClassifier(strategy="most_frequent")), {}),
        "Multinomial Naive Bayes": (
            pipe(MultinomialNB()),
            {"features": features, "model__alpha": [0.005, 0.02, 0.05, 0.2, 1.0]},
        ),
        "Complement Naive Bayes": (
            pipe(ComplementNB()),
            {"features": features, "model__alpha": [0.05, 0.2, 0.5, 1.0]},
        ),
        "Logistic Regression": (
            pipe(LogisticRegression(max_iter=2000, random_state=seed)),
            {
                "features": features,
                # Penalty strength. scikit-learn 1.10 replaced C with alpha = 1 / C.
                "model__alpha": [0.1, 0.33, 1.0, 3.3],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Linear SVM": (
            pipe(LinearSVC(random_state=seed)),
            {
                "features": features,
                "model__C": [0.01, 0.03, 0.1, 0.3, 1.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
    }


def describe(params: dict) -> dict:
    """Readable version of the winning settings."""
    out = {}
    for key, value in params.items():
        if key == "features":
            out["features"] = "words" if type(value).__name__ == "TfidfVectorizer" else "words + characters"
        else:
            out[key.removeprefix("model__")] = value
    return out


def train_classifier(
    texts: pd.Series, y: pd.Series, groups: pd.Series, labels: list[str]
) -> tuple[CalibratedClassifierCV, dict, np.ndarray]:
    """Pick a model by cross-validation, then measure it once on held-out customers.

    Returns (fitted model, report, positions of the test rows).
    """
    train, test = group_split(y, groups)
    x_train, y_train, g_train = texts.iloc[train], y.iloc[train], groups.iloc[train]
    x_test, y_test, g_test = texts.iloc[test], y.iloc[test], groups.iloc[test]
    folds = StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED + 1)
    splits = list(folds.split(x_train, y_train, g_train))

    comparison, searches = [], {}
    for name, (pipeline, grid) in candidates().items():
        started = time.perf_counter()
        search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=splits, n_jobs=-1)
        search.fit(x_train, y_train)
        searches[name] = search
        held_out = score_labels(y_test, search.predict(x_test), labels)
        comparison.append(
            {
                "model": name,
                "settings": describe(search.best_params_),
                "cv_macro_f1": float(search.best_score_),
                "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                "test_macro_f1": held_out["macro_f1"],
                "test_accuracy": held_out["accuracy"],
                "search_seconds": round(time.perf_counter() - started, 1),
            }
        )
        print(f"  {name}: cv {search.best_score_:.3f}  test {held_out['macro_f1']:.3f}")

    # Test scores are listed for comparison only. The choice uses cross-validation.
    best = max(comparison, key=lambda row: row["cv_macro_f1"])["model"]
    pipeline = searches[best].best_estimator_

    # Temperature scaling turns scores into honest probabilities and leaves
    # the predicted label unchanged. It is fitted on training folds only.
    model = CalibratedClassifierCV(pipeline, method="temperature", cv=splits, ensemble=False)
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    report = {
        "selected_model": best,
        "settings": describe(searches[best].best_params_),
        "labels": labels,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_customers": int(g_train.nunique()),
        "test_customers": int(g_test.nunique()),
        "comparison": comparison,
        "test": score_labels(y_test, predicted, labels),
        "test_macro_f1_interval": macro_f1_interval(y_test, predicted, g_test, labels),
        "confidence": confidence_table(y_test, predicted, probabilities.max(axis=1)),
        "sklearn_version": sklearn.__version__,
    }
    return model, report, test


def out_of_fold(model: CalibratedClassifierCV, texts, y, groups) -> np.ndarray:
    """Predictions for every ticket from a copy that never saw that customer."""
    folds = StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED + 2)
    base = model.calibrated_classifiers_[0].estimator
    return cross_val_predict(base, texts, y, groups=groups, cv=folds, n_jobs=-1)
