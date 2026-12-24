from html import escape

import streamlit as st

from supportiq import config
from supportiq.ml.predict import InvalidMessage
from supportiq.ui.components import (
    confidence_text,
    dot,
    facts,
    get_analyser,
    get_report,
    page_header,
    points_table,
    soften,
)

EXAMPLES = {
    "Cancelled flight": "My flight tomorrow was cancelled and I have been on hold for 3 hours. "
    "I need to be rebooked tonight.",
    "Missing bag": "Landed two days ago and my suitcase still hasn't arrived. Nobody answers "
    "the baggage line.",
    "Praise": "Huge thanks to the crew on this morning's flight, they were wonderful with my kids.",
    "Question": "Do you allow small dogs in the cabin on flights to Denver?",
}

page_header(
    "Ticket analysis",
    "Paste a customer message to see its likely sentiment, category, priority and department.",
)
analyser = get_analyser()


def use_example() -> None:
    if choice := st.session_state.example:
        st.session_state.message = EXAMPLES[choice]
        st.session_state.submitted = EXAMPLES[choice]


st.pills(
    "Try an example (written for this demo, not real tickets)",
    list(EXAMPLES),
    key="example",
    on_change=use_example,
)
with st.form("analyse", border=False):
    message = st.text_area(
        "Customer message",
        key="message",
        height=120,
        placeholder="For example: my bag did not arrive in Boston and nobody can tell me where it is",
    )
    if st.form_submit_button("Analyse message", type="primary"):
        st.session_state.submitted = message

if "submitted" not in st.session_state:
    st.caption("Messages are analysed in memory and are not saved.")
    st.stop()

try:
    result = analyser.analyse(st.session_state.submitted)
except InvalidMessage as problem:
    st.warning(str(problem), icon=":material/edit_note:")
    st.stop()

st.divider()
if result.known_words < 2:
    st.warning(
        "The models recognise almost none of these words, so the result is close to a guess. "
        "They only know English messages about air travel.",
        icon=":material/translate:",
    )
elif result.needs_review:
    st.warning(
        "Confidence is low. Have someone check the result before routing this ticket.",
        icon=":material/person_search:",
    )

if result.sentiment == "Negative":
    category_note = confidence_text(result.category_confidence)
elif result.sentiment == "Neutral" and result.category in config.CATEGORIES:
    category_note = f"Closest topic, {confidence_text(result.category_confidence)}"
elif result.sentiment == "Neutral":
    category_note = "No clear complaint topic"
else:
    category_note = "Read as praise"

facts(
    [
        ("Sentiment", dot(result.sentiment), confidence_text(result.sentiment_confidence)),
        ("Category", escape(result.category), category_note),
        ("Priority", dot(result.priority.level), f"{result.priority.score} points, set by rules"),
        ("Send to", escape(result.department), "Follows from the category"),
    ]
)

left, right = st.columns([1.2, 1], gap="large")
with left:
    st.subheader("Words behind the result", anchor=False)
    targets = {"Sentiment": "sentiment"}
    if result.category in config.CATEGORIES:
        targets["Category"] = "category"
    shown = st.segmented_control("Explain", list(targets), default="Sentiment", required=True)
    influence = analyser.word_influence(st.session_state.submitted, targets.get(shown, "sentiment"))
    strongest = max((abs(change) for _, change in influence), default=0) or 1
    pieces = []
    for word, change in influence:
        strength = abs(change) / strongest
        if abs(change) < 0.005 or strength < 0.12:
            pieces.append(escape(soften(word)))
            continue
        colour = "243,181,74" if change > 0 else "143,160,163"
        pieces.append(
            f'<mark style="background:rgba({colour},{0.2 + 0.6 * strength:.2f})" '
            f'title="{change:+.1%}">{escape(soften(word))}</mark>'
        )
    st.html(f'<p class="siq-message">{" ".join(pieces)}</p>')
    label = (
        result.sentiment
        if shown != "Category"
        else max(result.category_scores, key=result.category_scores.get)
    )
    st.caption(
        f"Amber words push towards “{label}”, grey words push away. Each word is removed in turn "
        "to see how far the confidence moves."
    )
with right:
    st.subheader("Priority points", anchor=False)
    if result.priority.reasons:
        points_table(result.priority.reasons, result.priority.score)
    else:
        st.write("No rule matched, so the ticket stays at low priority.")
    st.caption("High from 5 points, medium from 3. These are fixed rules, not a trained model.")

with st.expander("All class probabilities"):
    a, b = st.columns(2, gap="large")
    column = {
        "Probability": st.column_config.ProgressColumn(
            "Probability", format="percent", min_value=0, max_value=1
        )
    }
    for area, name, scores in (
        (a, "Sentiment", result.sentiment_scores),
        (b, "Category", result.category_scores),
    ):
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        area.dataframe(
            {name: [k for k, _ in ranked], "Probability": [v for _, v in ranked]},
            column_config=column,
            hide_index=True,
        )
    if result.sentiment != "Negative":
        st.caption("The category model learned from complaints only, so treat its scores here as a hint.")

metrics = get_report("metrics.json")
st.caption(
    f"On test tickets from customers the models had not seen, sentiment was right "
    f"{metrics['sentiment']['test']['accuracy']:.0%} of the time and category "
    f"{metrics['category']['test']['accuracy']:.0%}."
)
