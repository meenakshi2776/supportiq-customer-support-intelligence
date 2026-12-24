import pandas as pd
import streamlit as st

from supportiq.ui import charts
from supportiq.ui.components import facts, get_report, page_header, soften

metrics = get_report("metrics.json")
page_header(
    "Model performance",
    "Measured on tickets from customers who do not appear anywhere in the training data.",
)
task = st.segmented_control("Model", ["Sentiment", "Category"], default="Sentiment", required=True)
report = metrics[(task or "Sentiment").lower()]
test, labels = report["test"], report["labels"]
low, high = report["test_macro_f1_interval"]

facts(
    [
        ("Selected model", report["selected_model"], f"Features: {report['settings']['features']}"),
        ("Macro F1", f"{test['macro_f1']:.3f}", f"95% interval {low:.3f} to {high:.3f}"),
        (
            "Accuracy",
            f"{test['accuracy']:.1%}",
            f"Always guessing the largest class: {report['comparison'][0]['test_accuracy']:.1%}",
        ),
        ("Test tickets", f"{report['test_rows']:,}", f"{report['train_rows']:,} used for training"),
    ]
)

st.subheader("Model comparison", anchor=False)
comparison = pd.DataFrame(report["comparison"])
st.altair_chart(charts.model_comparison(comparison), theme=None)
st.caption(
    "Macro F1 gives every class equal weight, which matters because the classes are uneven. The "
    "model is chosen by cross-validation score. Lines show one standard deviation across five folds."
)
with st.expander("Scores and settings as a table"):
    table = comparison.assign(
        settings=comparison["settings"].map(lambda s: ", ".join(f"{k}: {v}" for k, v in s.items()))
    )
    st.dataframe(
        table[["model", "cv_macro_f1", "cv_std", "test_macro_f1", "test_accuracy", "settings"]],
        hide_index=True,
        column_config={
            "model": "Model",
            "cv_macro_f1": st.column_config.NumberColumn("CV macro F1", format="%.3f"),
            "cv_std": st.column_config.NumberColumn("CV spread", format="%.3f"),
            "test_macro_f1": st.column_config.NumberColumn("Test macro F1", format="%.3f"),
            "test_accuracy": st.column_config.NumberColumn("Test accuracy", format="%.3f"),
            "settings": st.column_config.TextColumn("Best settings", width="large"),
        },
    )

st.subheader("Confusion matrix", anchor=False)
cells = pd.DataFrame(
    [
        {"Actual": actual, "Predicted": predicted, "tickets": count, "share": count / sum(row)}
        for actual, row in zip(labels, test["confusion_matrix"], strict=True)
        for predicted, count in zip(labels, row, strict=True)
    ]
)
cells["text"] = [
    f"{c:,} ({s:.0%})" if len(labels) <= 3 else f"{c:,}"
    for c, s in zip(cells["tickets"], cells["share"], strict=True)
]
cells["Share of actual"] = cells["share"].map("{:.1%}".format)
st.altair_chart(
    charts.heatmap(
        cells,
        "Predicted",
        "Actual",
        "share",
        "text",
        labels,
        labels,
        x_title="Predicted",
        y_title="Actual",
        tooltip=["Actual:N", "Predicted:N", "tickets:Q", "Share of actual:N"],
    ),
    theme=None,
)
st.caption("Rows are the true label. Darker cells hold a larger share of that row.")

left, right = st.columns([1.1, 1], gap="large")
with left:
    st.subheader("Classification report", anchor=False)
    per_class = pd.DataFrame(test["per_class"]).T.rename_axis("Class").reset_index()
    number = {
        name: st.column_config.NumberColumn(title, format="%.3f")
        for name, title in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
    }
    st.dataframe(
        per_class,
        hide_index=True,
        column_config=number | {"support": st.column_config.NumberColumn("Tickets", format="%d")},
    )
    st.caption("Precision: how often a predicted label is right. Recall: how many true cases are found.")
with right:
    st.subheader("Can the confidence be trusted?", anchor=False)
    st.altair_chart(charts.confidence_chart(pd.DataFrame(report["confidence"]["bins"])), theme=None)
    st.caption(
        "Points on the dashed line mean the stated confidence matches reality. Average gap: "
        f"{report['confidence']['expected_calibration_error']:.1%}."
    )

st.subheader("Where the model goes wrong", anchor=False)
agree = {row["group"]: row for row in report["by_agreement"]}
st.write(
    f"When the people labelling a ticket fully agreed on its sentiment, the {task.lower()} model is "
    f"right {agree['Labellers agreed fully']['accuracy']:.0%} of the time. When they disagreed, that "
    f"falls to {agree['Labellers disagreed']['accuracy']:.0%}. Some errors come from messages that "
    "people also find hard to judge."
)
mistakes = pd.DataFrame(report["confident_mistakes"])
mistakes["message"] = mistakes["message"].map(soften)
st.dataframe(
    mistakes[["message", "actual", "predicted", "confidence"]],
    hide_index=True,
    column_config={
        "message": st.column_config.TextColumn("Confident mistakes on test tickets", width=560),
        "actual": "Label",
        "predicted": "Predicted",
        "confidence": st.column_config.NumberColumn("Confidence", format="percent"),
    },
)

st.subheader("Limitations", anchor=False)
weakest = sorted(test["per_class"].items(), key=lambda item: item[1]["f1"])[:2]
st.markdown(
    f"""
- **Weakest classes:** {weakest[0][0]} (F1 {weakest[0][1]["f1"]:.2f}) and {weakest[1][0].lower()}
  (F1 {weakest[1][1]["f1"]:.2f}).
- **One label per ticket.** A message about a delay *and* a lost bag can only have one category,
  so some counted errors are reasonable readings.
- **Narrow source.** Training text is short English tweets to US airlines from nine days in 2015.
  Expect lower accuracy on emails, chat, other industries or newer slang.
- **Sarcasm** is often read literally, because the models look at words and not intent.
- **Priority and department are rules.** They have no measured accuracy, because the dataset holds
  no correct answers to compare with.
"""
)
