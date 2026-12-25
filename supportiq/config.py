"""Project-wide paths, labels and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "Tweets.csv"
SAMPLE_UPLOAD_PATH = ROOT / "data" / "sample_tickets.csv"
TICKETS_PATH = ROOT / "data" / "processed" / "tickets.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SENTIMENT_MODEL_PATH = MODEL_DIR / "sentiment.joblib"
CATEGORY_MODEL_PATH = MODEL_DIR / "category.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
EDA_PATH = REPORT_DIR / "eda.json"

SEED = 42
N_FOLDS = 5
MAX_MESSAGE_CHARS = 2000
MAX_UPLOAD_ROWS = 5000

# Two unrelated repositories carry byte-identical copies of the Kaggle file.
# Both URLs are pinned to a commit and the download is checked against the hash.
RAW_URLS = [
    "https://raw.githubusercontent.com/satyajeetkrjha/"
    "kaggle-Twitter-US-Airline-Sentiment-/"
    "3917cf4dd82acd1604b497d6001a9ea65e2a4b6d/Tweets.csv",
    "https://raw.githubusercontent.com/geoffbacon/computational-text-analysis/"
    "488a967a70e51632753262ba4fb1a4c63bfaff0f/day-4/data/tweets.csv",
]
RAW_SHA256 = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"
DATASET_PAGE = "https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment"
DATASET_LICENCE = "CC BY-NC-SA 4.0"
DATASET_LICENCE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"

# Both links are public by design. The feed holds approved messages only.
LIVE_FORM_URL = (
    "https://docs.google.com/forms/d/e/1FAIpQLSfPSmPz-4N97kHRQ-Yx8RCCUouIpCJ3vPhhx1sbCfwnn_2quQ/viewform"
)
LIVE_FEED_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vT3O1_Av2Nus-tI62PEbfaMXz9a-HjH3D3E1m4LCNFEcWSk8nDM-hREpm55yGM231-OmcJxmdAG7gpC"
    "/pub?gid=1462572864&single=true&output=csv"
)
LIVE_TIME_ZONE = "Asia/Kolkata"
LIVE_CACHE_SECONDS = 120

SENTIMENTS = ["Negative", "Neutral", "Positive"]
PRIORITIES = ["High", "Medium", "Low"]

# Source label -> label used in the product.
CATEGORY_MAP = {
    "Customer Service Issue": "Customer service",
    "Late Flight": "Flight delay",
    "Cancelled Flight": "Flight cancellation",
    "Lost Luggage": "Baggage",
    "Damaged Luggage": "Baggage",
    "Bad Flight": "Onboard experience",
    "Flight Booking Problems": "Booking and website",
    "Flight Attendant Complaints": "Staff conduct",
    "longlines": "Queues and waiting",
    "Can't Tell": "Unspecified complaint",
}
UNSPECIFIED = "Unspecified complaint"
NO_COMPLAINT = "No complaint"
# Categories the classifier can predict.
CATEGORIES = [
    "Customer service",
    "Flight delay",
    "Flight cancellation",
    "Baggage",
    "Onboard experience",
    "Booking and website",
    "Staff conduct",
    "Queues and waiting",
]

DEPARTMENTS = {
    "Customer service": "Customer Care",
    "Flight delay": "Flight Operations",
    "Flight cancellation": "Rebooking and Refunds",
    "Baggage": "Baggage Services",
    "Onboard experience": "Inflight Experience",
    "Booking and website": "Digital and Reservations",
    "Staff conduct": "Customer Relations",
    "Queues and waiting": "Airport Operations",
    UNSPECIFIED: "Customer Care",
    NO_COMPLAINT: "Customer Relations",
}

# Airlines with fewer tickets than this are left out of comparisons.
MIN_AIRLINE_TICKETS = 50

# Below this confidence the app asks for a human check of the category.
REVIEW_THRESHOLD = 0.50
