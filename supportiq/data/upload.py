"""Read a customer's own CSV and turn it into a ticket table.

Uploaded tickets have no human labels. Sentiment and category are model
predictions, so this table is never mixed with the original dataset.
"""

import io
import re

import pandas as pd

from supportiq import config
from supportiq.data.text import has_words, mask_personal_data
from supportiq.ml.predict import TicketAnalyser

MESSAGE_NAMES = (
    "message",
    "text",
    "description",
    "complaint",
    "body",
    "comment",
    "query",
    "issue",
    "feedback",
)
DATE_NAMES = ("created_at", "date", "created", "timestamp", "received", "time", "submitted")


class UploadError(ValueError):
    """The file cannot be used. The text explains how to fix it."""


class EmptyFile(UploadError):
    """The file has a header but no rows."""


def read_csv(content: bytes, keep_newest: bool = False) -> pd.DataFrame:
    """Parse a CSV saved by common spreadsheet tools. Every column is read as text.

    With keep_newest, a file over the row limit keeps its last rows instead of being refused.
    """
    if not content.strip():
        raise UploadError("The file is empty. Choose a CSV with a header row and at least one ticket.")
    if b"\x00" in content[:4096]:
        raise UploadError("This does not look like a CSV. In Excel, use Save As and choose “CSV UTF-8”.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252", errors="replace")

    header = text.lstrip().splitlines()[0]
    separator = max(",;\t", key=header.count)
    if separator not in header:
        # One column only: commas inside messages are ordinary punctuation.
        separator = "\x1f"
    try:
        table = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, skip_blank_lines=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise UploadError(
            "The rows do not line up with the header. Put messages that contain commas in double quotes."
        ) from error
    table.columns = [str(name).strip() for name in table.columns]
    table = table.dropna(how="all").reset_index(drop=True)
    if table.empty:
        raise EmptyFile("The file has a header but no tickets. Add at least one row.")
    if keep_newest:
        table = table.tail(config.MAX_UPLOAD_ROWS).reset_index(drop=True)
    if len(table) > config.MAX_UPLOAD_ROWS:
        raise UploadError(
            f"The file has {len(table):,} rows. Split it into files of {config.MAX_UPLOAD_ROWS:,} or fewer."
        )
    return table


def _by_name(columns: list[str], wanted: tuple[str, ...]) -> str | None:
    for name in wanted:
        for column in columns:
            if name in re.split(r"[^a-z]+", column.lower()) or column.lower() == name:
                return column
    return None


def guess_message_column(table: pd.DataFrame) -> str:
    """A column with a familiar name, otherwise the one with the longest text."""
    columns = list(table.columns)
    lengths = table.fillna("").apply(lambda column: column.str.len().mean())
    return _by_name(columns, MESSAGE_NAMES) or str(lengths.idxmax())


def guess_date_column(table: pd.DataFrame) -> str | None:
    return _by_name(list(table.columns), DATE_NAMES)


def parse_dates(values: pd.Series, day_first: bool) -> pd.Series:
    """Read dates, leaving unreadable ones blank. Year-first dates are never swapped."""
    values = values.astype("string").str.strip()
    year_first = values.str.match(r"\d{4}-\d{1,2}-\d{1,2}", na=False)
    dates = pd.Series(pd.NaT, index=values.index, dtype="datetime64[us, UTC]")
    for rows, flag in ((year_first, False), (~year_first, day_first)):
        if rows.any():
            dates[rows] = pd.to_datetime(
                values[rows], errors="coerce", format="mixed", dayfirst=flag, utc=True
            )
    return dates.dt.tz_localize(None)


def build_tickets(
    table: pd.DataFrame,
    analyser: TicketAnalyser,
    message_column: str,
    date_column: str | None = None,
    day_first: bool = True,
    prefix: str = "U",
) -> tuple[pd.DataFrame, dict]:
    """Predict every usable row. Returns (tickets, counts for the summary)."""
    messages = table[message_column].fillna("").str.strip()
    fits = messages.str.len() <= config.MAX_MESSAGE_CHARS
    usable = fits & messages.map(has_words)
    if not usable.any():
        raise UploadError(f"No row in “{message_column}” has text to analyse. Choose another column.")

    # Personal details are masked before anything is stored or shown.
    masked = messages[usable].map(mask_personal_data)
    results = analyser.analyse_many(masked.tolist())
    dates = (
        parse_dates(table[date_column], day_first)[usable]
        if date_column
        else pd.Series(pd.NaT, index=masked.index, dtype="datetime64[us]")
    )
    tickets = pd.DataFrame(
        {
            "ticket_id": [f"{prefix}-{i:05d}" for i in range(1, len(masked) + 1)],
            "created_at": dates.to_numpy(),
            "airline": "",
            "message": masked.to_numpy(),
            "sentiment": [r.sentiment for r in results],
            "sentiment_confidence": [round(r.sentiment_confidence, 3) for r in results],
            "category": [r.category for r in results],
            "category_confidence": [round(r.category_confidence, 3) for r in results],
            "priority": [r.priority.level for r in results],
            "priority_score": [r.priority.score for r in results],
            "department": [r.department for r in results],
            "needs_review": [r.needs_review or r.known_words < 2 for r in results],
            "tone": [r.tone for r in results],
        }
    )
    summary = {
        "rows": len(table),
        "tickets": len(tickets),
        "too_long": int((~fits).sum()),
        "no_text": int((fits & ~usable).sum()),
        "dates_missing": int(tickets["created_at"].isna().sum()) if date_column else 0,
        "has_dates": bool(tickets["created_at"].notna().any()),
    }
    return tickets, summary
