# SupportIQ – Intelligent Customer Support Analytics

SupportIQ reads customer support messages and works out how the customer feels, what the problem is, how urgent
it looks and which team should handle it. It also shows complaint trends across 14,427 real tickets.

Built with scikit-learn and Streamlit, using classic machine learning and no paid APIs.

**Live app:** https://supportiq-customer-support-intelligence.streamlit.app/

![Overview page](docs/screenshots/overview.png)

## Problem statement

Support teams receive more messages than they can read in order. An urgent message can wait behind routine ones,
and patterns across thousands of complaints are hard to see one ticket at a time.

## Objectives

- Classify sentiment and complaint category with trained, properly tested models.
- Suggest a priority and a department in a way anyone can check.
- Make complaint patterns easy to explore.
- Be clear about which outputs are machine learning, which are rules, and how reliable each one is.

## Features

| Page | What it does |
|---|---|
| Overview | Ticket totals, sentiment, priority, categories and findings computed from the data |
| Analytics | Complaint trend by hour, 6 hours or day, repeated phrases, airline and category comparisons |
| Ticket analysis | Enter a message to get sentiment, category, priority, department and the words behind the result |
| Live tickets | Reads approved tickets from a public Google Form and predicts each one |
| Upload tickets | Upload a CSV of up to 5,000 of your own tickets, get predictions for each, and view them on the reporting pages |
| Ticket explorer | Search and filter every ticket, open the details, export to CSV |
| Model performance | Model comparison, confusion matrix, classification report, calibration and errors |
| About | Data, method and limitations |

### Machine learning or rules?

| Output | Produced by |
|---|---|
| Sentiment | Trained model |
| Category | Trained model |
| Priority | Fixed points rules, because the dataset has no priority labels |
| Department | Lookup from the category |

## Screenshots

| Ticket analysis | Ticket explorer |
|---|---|
| ![Ticket analysis](docs/screenshots/ticket-analysis.png) | ![Ticket explorer](docs/screenshots/ticket-explorer.png) |

| Analytics | Model performance |
|---|---|
| ![Analytics](docs/screenshots/analytics.png) | ![Model performance](docs/screenshots/model-performance.png) |

![Upload tickets](docs/screenshots/upload-tickets.png)

### Live tickets

Anyone can send a demo ticket through a [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfPSmPz-4N97kHRQ-Yx8RCCUouIpCJ3vPhhx1sbCfwnn_2quQ/viewform).
The answers go to a private Google Sheet. The project owner approves each one, and only approved messages are
published as a CSV feed that the app reads. The form does not collect names or email addresses.

- These are demo submissions, not complaints to a real airline.
- Sentiment and category are predictions. Live tickets are never mixed with the original dataset.
- The app reads the feed at most every two minutes. Google can take a few more minutes to publish a change.
- To use your own form, change `LIVE_FORM_URL` and `LIVE_FEED_URL` in `supportiq/config.py`.

![Live tickets](docs/screenshots/live-tickets.png)

### Uploading your own tickets

The file needs a header row and one column of messages. A date column is optional and adds the trend chart. Try it
with [data/sample_tickets.csv](data/sample_tickets.csv), whose messages were written for this demo.

- Uploads are analysed in memory for one visit. They are not saved or added to the original dataset.
- Sentiment and category are predictions, and the app labels them that way. They do not change the evaluation results.
- Links, emails, phone numbers and booking references are masked before results are shown.

## Dataset

[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) by
CrowdFlower, licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). It holds
14,640 real tweets sent to US airlines from 16 to 24 February 2015. People labelled the sentiment of each
tweet and the reason for each negative one.

It was chosen because the messages are real, and both targets were labelled by people. Columns are described in
[data/README.md](data/README.md).

After cleaning, 9,075 tickets are negative, 3,029 neutral and 2,323 positive.

## Technologies

Python 3.13, pandas, NumPy, scikit-learn, Streamlit, Altair, pytest and Ruff.

## Architecture

![Architecture diagram](docs/architecture.svg)

```
app.py                  Entry point and navigation
app_pages/              One file per page
supportiq/
  config.py             Paths, labels and constants
  pipeline.py           Rebuilds data, models and reports
  eda.py                Exploratory summary
  data/                 Download, text repair and masking, cleaning, uploads, live feed
  ml/                   Features, training, evaluation, errors, priority rules, prediction
  ui/                   Theme, components, charts and findings
data/processed/         Cleaned tickets
models/                 Trained models
reports/                Measured results as JSON
tests/                  Unit, model and page tests
```

## Data preprocessing

| Step | Rows | Why |
|---|---|---|
| Remove repeated tweet numbers | 155 removed | The same tweet was labelled twice. The label with higher agreement is kept |
| Repair damaged words | 1,525 changed | See below |
| Mask personal details | | Links, emails, phone numbers, booking references and private account names |
| Remove messages without words | 2 removed | Nothing to learn from |
| Remove repeats by one customer | 56 removed | Same person, same text |
| Correct the airline | 2,202 changed | Tweets to @JetBlue were filed under "Delta" |
| Merge lost and damaged luggage | | Damaged luggage has too few examples, and both go to the same team |

**Damaged text.** A find-and-replace in the published file turned "cancelled" into "Cancelled Flightled", "late" into
"Late Flight" and "booking" into "Flight Booking Problems". No intact lower-case "cancel", "late" or "booking" is
left in the file, so the change can be reversed. The effect was measured on the category model with 5-fold
cross-validation:

- Trained and tested on damaged text: macro F1 0.608. On repaired text: 0.611. The overall score barely moves.
- On the 1,262 affected messages, a model trained on damaged text but given normal wording is right
  71.4% of the time. After the repair it is 74.2%.

**For the models,** text is lower-cased, numbers become one token, and airline names are removed so the model cannot
learn "this airline is usually negative". Stop words stay in, because "not" matters.

## Machine learning methodology

1. **Split by customer.** 20% of tickets are held out. All messages from one customer, and all identical messages,
   stay on the same side, which prevents leakage.
2. **Features.** TF-IDF on words and word pairs, compared with the same plus 2 to 5 letter sequences.
3. **Models.** A majority-class baseline, Multinomial and Complement Naive Bayes, logistic regression and linear SVM.
4. **Tuning.** Grid search with 5-fold cross-validation, also grouped by customer. Vectorisers are fitted inside each fold.
5. **Metric.** Macro F1, because the classes are uneven and accuracy would reward ignoring small ones.
6. **Selection.** By cross-validation score only. Test scores are reported, not used to choose.
7. **Calibration.** Temperature scaling, so that a stated confidence of 80% is right about 80% of the time.

The category model is trained on complaints with a known reason. The 1,177 complaints whose reason the
labellers could not tell are left out of training and testing.

**Priority points.** Negative sentiment adds 1 and the issue type adds 0 to 2. Safety or health terms add 4. Being stranded, or
unresolved after earlier contact, adds 2 each. Time pressure, long waits and refund or churn terms add 1 each. High starts at 5
points and medium at 3. See [supportiq/ml/priority.py](supportiq/ml/priority.py).

## Model evaluation results

All figures come from `reports/metrics.json`. A test reloads the saved models and checks that the scores can be reproduced.

### Sentiment

2,885 test tickets. Accuracy **82.3%**, macro F1 **0.769** (95% interval 0.747 to 0.791).

| Model | CV macro F1 | Test macro F1 | Test accuracy |
|---|---|---|---|
| **Linear SVM** (selected) | 0.765 ± 0.016 | 0.769 | 0.823 |
| Logistic Regression | 0.760 ± 0.015 | 0.764 | 0.811 |
| Complement Naive Bayes | 0.735 ± 0.008 | 0.752 | 0.812 |
| Multinomial Naive Bayes | 0.730 ± 0.012 | 0.745 | 0.810 |
| Majority class baseline | 0.257 ± 0.000 | 0.257 | 0.629 |

| Class | Precision | Recall | F1 | Test tickets |
|---|---|---|---|---|
| Negative | 0.879 | 0.901 | 0.890 | 1,815 |
| Neutral | 0.682 | 0.671 | 0.677 | 605 |
| Positive | 0.772 | 0.714 | 0.742 | 465 |

### Category

1,580 test tickets, 8 classes. Accuracy **67.7%**, macro F1 **0.597** (95% interval 0.567 to 0.627).

| Model | CV macro F1 | Test macro F1 | Test accuracy |
|---|---|---|---|
| **Linear SVM** (selected) | 0.609 ± 0.022 | 0.597 | 0.677 |
| Logistic Regression | 0.597 ± 0.018 | 0.592 | 0.661 |
| Complement Naive Bayes | 0.539 ± 0.024 | 0.559 | 0.680 |
| Multinomial Naive Bayes | 0.531 ± 0.022 | 0.570 | 0.659 |
| Majority class baseline | 0.067 ± 0.000 | 0.067 | 0.365 |

| Class | Precision | Recall | F1 | Test tickets |
|---|---|---|---|---|
| Customer service | 0.781 | 0.694 | 0.735 | 576 |
| Flight delay | 0.735 | 0.721 | 0.728 | 330 |
| Flight cancellation | 0.718 | 0.735 | 0.726 | 166 |
| Baggage | 0.701 | 0.780 | 0.738 | 159 |
| Onboard experience | 0.557 | 0.518 | 0.536 | 114 |
| Booking and website | 0.466 | 0.596 | 0.523 | 104 |
| Staff conduct | 0.486 | 0.547 | 0.515 | 95 |
| Queues and waiting | 0.235 | 0.333 | 0.276 | 36 |

### What the errors show

- Linear SVM and logistic regression are close. The gap is within the spread between folds.
- Sentiment accuracy is 90% where labellers fully agreed and 62% where they did not.
- The most common category error is customer service predicted as booking and website (47 tickets).
- "Queues and waiting" is the weakest class, with only 36 test tickets.
- The average gap between stated confidence and accuracy is 1.4 percentage points for sentiment and 4.1 for category.

## Run locally

Needs Python 3.12 or newer. Developed and tested on 3.13.

```bash
git clone https://github.com/meenakshi2776/supportiq-customer-support-intelligence.git
cd supportiq-customer-support-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

Rebuild the data and models (about 5 minutes on 2 CPU cores):

```bash
python -m supportiq.pipeline
```

## Deployment

The app runs on [Streamlit Community Cloud](https://share.streamlit.io), which is free. To deploy your own copy, fork this
repository and follow these steps. The models and data are included, so
nothing is trained on the server.

1. Sign in with GitHub and choose **Create app**.
2. Select your repository, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose Python **3.13**.
4. Deploy, then set the app to public in its sharing settings if it is not already.

No secrets are needed.

## Limitations

- The data covers nine days in 2015, one industry and one channel. Expect lower accuracy on emails, chat or other industries.
- American Airlines tweets were collected only from 22 February, so ticket volume jumps on that day. Compare shares, not counts.
- Each ticket has one category, although some messages describe several problems.
- Sarcasm is often read literally.
- Priority and department have no measured accuracy, because the dataset holds no correct answers for them.
- Masking uses patterns and can miss personal details written in unusual ways.
- The dataset licence does not allow commercial use.

## Future improvements

- Allow several categories per ticket.
- Test on messages from another channel or industry.
- Let the owner correct live predictions, and retrain on the corrections.
- Collect priority labels from support staff and compare the rules with them.
- Collect more examples of the smallest classes.

## Licence

Code: [MIT](LICENSE). Data and trained models: [CC BY-NC-SA 4.0](data/README.md). Fonts: SIL Open Font License, see `static/fonts`.
