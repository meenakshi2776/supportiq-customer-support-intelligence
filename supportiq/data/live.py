"""Read approved tickets from the public Google Sheet behind the ticket form.

The sheet only publishes rows that the owner has approved, with a UTC time and
the message. Rows that are not approved never reach this app.
"""

import urllib.request

import pandas as pd

from supportiq import config
from supportiq.data.upload import EmptyFile, UploadError, build_tickets, read_csv
from supportiq.ml.predict import TicketAnalyser

COLUMNS = {"date", "message"}
MAX_BYTES = 5_000_000


class LiveFeedError(RuntimeError):
    """The live sheet cannot be read right now."""


def fetch_feed(url: str = config.LIVE_FEED_URL) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            content = response.read(MAX_BYTES + 1)
    except (OSError, ValueError) as error:
        raise LiveFeedError("The live ticket sheet did not answer.") from error
    if len(content) > MAX_BYTES:
        raise LiveFeedError("The live ticket sheet is too large to load.")
    return content


def load_live_tickets(analyser: TicketAnalyser) -> pd.DataFrame | None:
    """Predicted tickets, newest data last, or None when nothing is approved yet."""
    content = fetch_feed()
    # Google answers with a web page when the sheet is no longer published, so
    # the header is checked before an empty result is trusted.
    header = content.decode("utf-8-sig", errors="replace").split("\n", 1)[0].strip().split(",")
    if not set(header) >= COLUMNS:
        raise LiveFeedError("The live ticket sheet is not in the expected format.")
    try:
        table = read_csv(content, keep_newest=True)
    except EmptyFile:
        return None
    except UploadError as error:
        raise LiveFeedError("The live ticket sheet is not in the expected format.") from error
    try:
        tickets, _ = build_tickets(table, analyser, "message", "date", prefix="L")
    except UploadError:
        return None
    tickets["created_at"] = (
        tickets["created_at"].dt.tz_localize("UTC").dt.tz_convert(config.LIVE_TIME_ZONE).dt.tz_localize(None)
    )
    return tickets
