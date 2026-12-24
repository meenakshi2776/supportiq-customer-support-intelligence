# Data

`sample_tickets.csv` holds messages written for this demo, to try the upload page. They are not real tickets.
Everything below is about the real dataset.

`processed/tickets.csv` is derived from
[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment),
published by CrowdFlower (later Figure Eight).

**Licence:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). You may share and adapt
it with credit, for non-commercial purposes, under the same licence. The ticket table and the trained models in
`models/` are shared under the same terms.

**Changes made:** text repaired, duplicates removed, personal details masked, labels renamed, 2,202 airline
labels corrected, and priority, department and out-of-fold predictions added. The code is in
`supportiq/data/clean.py`.

The raw file holds account names and locations, so it is not committed. `python -m supportiq.pipeline`
downloads it and checks it against a fixed SHA-256 hash.

## Columns in tickets.csv

| Column | Meaning | Origin |
|---|---|---|
| ticket_id | Number in order of arrival | Added |
| created_at | Time of the tweet, US Pacific | Source |
| airline | Airline addressed | Source, corrected |
| message | Tweet text, repaired and masked | Source, cleaned |
| sentiment | Negative, Neutral or Positive | Human label |
| sentiment_label_confidence | Agreement between labellers, 0 to 1 | Source |
| category | Reason for the complaint | Human label, renamed |
| priority, priority_score | Urgency and its points | Rules |
| department | Suggested team | Lookup |
| group | Anonymous number that keeps one customer's tickets together | Added |
| predicted_sentiment, predicted_category | Prediction by a model not trained on that customer | Model |
