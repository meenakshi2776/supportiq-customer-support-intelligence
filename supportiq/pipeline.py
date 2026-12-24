"""Rebuild everything: data, models and reports.

python -m supportiq.pipeline          full run
python -m supportiq.pipeline --data   data and exploratory summary only
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from supportiq import config, eda
from supportiq.data.clean import clean, save_log
from supportiq.data.download import download
from supportiq.data.text import normalise, repair_text
from supportiq.ml import errors
from supportiq.ml.train import out_of_fold, train_classifier


def write_json(path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(download())
    tickets, log = clean(raw)
    save_log(log)
    write_json(config.EDA_PATH, eda.summarise(tickets, raw))
    print(f"{log['raw_rows']} raw rows -> {len(tickets)} tickets")
    return raw, tickets


def text_repair_check(raw: pd.DataFrame, category_model) -> dict:
    """Measure what the text repair changes for the category model.

    Same rows, folds and settings each time. "trained_damaged_used_on_real" is
    the case that matters in use: customers type "cancelled", not
    "Cancelled Flightled".
    """
    df = raw.sort_values("airline_sentiment_confidence", ascending=False, kind="stable")
    df = df.drop_duplicates("tweet_id")
    df = df.assign(target=df["negativereason"].map(config.CATEGORY_MAP))
    df = df[df["target"].isin(config.CATEGORIES)]
    damaged = df["text"].map(normalise)
    repaired = df["text"].map(repair_text).map(normalise)

    base = category_model.calibrated_classifiers_[0].estimator
    folds = StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
    scores = {
        "trained_and_tested_damaged": [],
        "trained_and_tested_repaired": [],
        "trained_damaged_used_on_real": [],
    }
    affected = damaged != repaired
    on_affected = {"trained_damaged_used_on_real": [], "trained_and_tested_repaired": []}
    y = df["target"]
    for train, test in folds.split(damaged, y, df["name"]):
        on_damaged = clone(base).fit(damaged.iloc[train], y.iloc[train])
        on_repaired = clone(base).fit(repaired.iloc[train], y.iloc[train])
        truth, hit = y.iloc[test], affected.iloc[test].to_numpy()
        runs = {
            "trained_and_tested_damaged": on_damaged.predict(damaged.iloc[test]),
            "trained_and_tested_repaired": on_repaired.predict(repaired.iloc[test]),
            "trained_damaged_used_on_real": on_damaged.predict(repaired.iloc[test]),
        }
        for name, predicted in runs.items():
            scores[name].append(f1_score(truth, predicted, average="macro"))
            if name in on_affected:
                on_affected[name].append(accuracy_score(truth[hit], predicted[hit]))
    return {
        "rows": len(df),
        "affected_rows": int(affected.sum()),
        "macro_f1": {k: float(np.mean(v)) for k, v in scores.items()},
        "accuracy_on_affected_rows": {k: float(np.mean(v)) for k, v in on_affected.items()},
    }


def analyse_errors(model, tickets, target, test, labels) -> dict:
    part = tickets.iloc[test]
    probabilities = model.predict_proba(part["message"].map(normalise))
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return {
        "top_confusions": errors.top_confusions(part[target], predicted),
        "by_agreement": errors.by_annotator_agreement(
            part[target], predicted, part["sentiment_label_confidence"], labels
        ),
        "confident_mistakes": errors.confident_mistakes(
            part, part[target], predicted, probabilities.max(axis=1)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", help="only rebuild the data")
    args = parser.parse_args()

    raw, tickets = build_data()
    if args.data:
        tickets.to_csv(config.TICKETS_PATH, index=False)
        return

    config.MODEL_DIR.mkdir(exist_ok=True)
    texts = tickets["message"].map(normalise)

    print("Sentiment")
    sentiment, sentiment_report, test = train_classifier(
        texts, tickets["sentiment"], tickets["group"], config.SENTIMENTS
    )
    sentiment_report |= analyse_errors(sentiment, tickets, "sentiment", test, config.SENTIMENTS)
    joblib.dump(sentiment, config.SENTIMENT_MODEL_PATH, compress=3)
    tickets["predicted_sentiment"] = out_of_fold(sentiment, texts, tickets["sentiment"], tickets["group"])

    print("Category")
    labelled = tickets["category"].isin(config.CATEGORIES)
    complaints = tickets[labelled]
    category, category_report, test = train_classifier(
        texts[labelled], complaints["category"], complaints["group"], config.CATEGORIES
    )
    category_report |= analyse_errors(category, complaints, "category", test, config.CATEGORIES)
    joblib.dump(category, config.CATEGORY_MODEL_PATH, compress=3)
    tickets.loc[labelled, "predicted_category"] = out_of_fold(
        category, texts[labelled], complaints["category"], complaints["group"]
    )

    print("Text repair check")
    repair = text_repair_check(raw, category)
    print(f"  {repair}")

    write_json(
        config.METRICS_PATH,
        {"sentiment": sentiment_report, "category": category_report, "text_repair_check": repair},
    )
    tickets.to_csv(config.TICKETS_PATH, index=False)


if __name__ == "__main__":
    main()
