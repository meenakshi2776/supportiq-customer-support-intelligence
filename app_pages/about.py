import streamlit as st

from supportiq import config
from supportiq.ui.components import get_report, page_header

eda, cleaning = get_report("eda.json"), get_report("cleaning.json")
metrics = get_report("metrics.json")
page_header("About SupportIQ", "What the project does, where its data comes from and how far to trust it.")

st.markdown(
    f"""
### Objective

Support teams receive more messages than they can read in order. SupportIQ sorts them: it estimates
how the customer feels, what the problem is, how urgent it looks and which team should take it.
It is a portfolio project, not a product in use at an airline.

### Which outputs are machine learning?

| Output | How it is produced |
|---|---|
| Sentiment | Trained model ({metrics["sentiment"]["selected_model"]}) |
| Category | Trained model ({metrics["category"]["selected_model"]}), learned from complaints |
| Priority | Fixed points rules, shown with every result |
| Department | Lookup from the category |

The Overview, Analytics and Ticket explorer pages use the labels people gave the tickets, not model
predictions. Priority and department are computed from those labels.

Live tickets and uploads are the exception: their sentiment and category are predictions, and they are never
mixed with the original dataset. Live tickets come from a public demo form and are approved by a person before
they appear. Uploads are analysed in memory for one visit.

### Dataset

[Twitter US Airline Sentiment]({config.DATASET_PAGE}), published by CrowdFlower (later Figure Eight)
under [{config.DATASET_LICENCE}]({config.DATASET_LICENCE_URL}), which rules out commercial use. It
holds real tweets sent to US airlines from 16 to 24 February 2015. Contributors labelled
the sentiment, and the reason for each negative tweet.

Of {cleaning["raw_rows"]:,} source rows, {cleaning["final_rows"]:,} remain after removing
{cleaning["dropped_duplicate_ids"]} repeated tweets, {cleaning["dropped_same_customer_same_text"]}
repeats by the same customer and {cleaning["dropped_no_words"]} without words. Account names, tweet
numbers and locations are not stored. Links, emails, phone numbers and booking references are masked
where patterns could find them.

The source filed {cleaning["airline_corrected_to_jetblue"]:,} tickets sent to @JetBlue under “Delta”.
They are corrected here. Strong language is masked on screen.

### Method

1. **Repair.** An old find-and-replace had turned “cancelled” into “Cancelled Flightled” and “late”
   into “Late Flight” across the source file. {cleaning["messages_repaired"]:,} messages were restored.
2. **Split by customer.** One in five tickets is held back for testing, and no customer appears on
   both sides.
3. **Features.** TF-IDF on words, word pairs and short letter sequences.
4. **Selection.** Naive Bayes, logistic regression and linear SVM are tuned with five-fold
   cross-validation on macro F1.
5. **Calibration.** Temperature scaling makes the confidence figures match real accuracy.

### Technology

Python, pandas, scikit-learn, Streamlit and Altair. Models are trained once and loaded from disk.

### Limitations

- Nine days of tweets cannot show seasonal or long-term trends.
- Tweets are public and skew towards problems, so the negative share is not a satisfaction score.
- American Airlines data starts on 22 February, later than the others.
- Priority weights are judgement calls. A real team should tune them against its own outcomes.

[Source code on GitHub](https://github.com/meenakshi2776/supportiq-customer-support-intelligence)
"""
)
