"""Text repair, privacy masking and normalisation.

`repair_text` and `mask_personal_data` produce the message people read.
`normalise` produces the string the models see.
"""

import html
import re

# An old find-and-replace on the published file turned these word stems into
# category labels ("cancelled" -> "Cancelled Flightled"). No intact lower-case
# stem survives in the file, so the replacement can be undone exactly.
_ARTEFACTS = {
    "Cancelled Flight": "cancel",
    "Flight Booking Problems": "booking",
    "Late Flight": "late",
}

AIRLINE_HANDLES = {
    "virginamerica",
    "united",
    "southwestair",
    "jetblue",
    "delta",
    "deltaassist",
    "usairways",
    "americanair",
}

_URL = re.compile(r"https?://\S*|www\.\S+", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
_HANDLE = re.compile(r"(?<!\w)@(\w+)")
_REFERENCE = re.compile(
    r"(\b(?:confirmation|conf|locator|pnr|reference|ref|record|reservation|booking|code|claim|case|file)\b"
    r"(?:\s+(?:number|num|no|code|is|locator))*\s*[:#.]*\s*)"
    r"(?=[A-Za-z]*\d|[A-Z]{6}\b)([A-Z0-9]{5,}\b)",
    re.I,
)

_BRANDS = re.compile(
    r"\b(?:virgin\s*america|virgin|united\s*airlines|united|southwest\s*air(?:lines)?|southwest"
    r"|jet\s*blue|delta(?:\s*assist)?|us\s*air(?:ways)?|american\s*air(?:lines)?)\b"
)
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_ELONGATED = re.compile(r"([a-z])\1{2,}")


def repair_text(text: str) -> str:
    """Undo the find-and-replace damage and HTML escaping."""
    for damaged, original in _ARTEFACTS.items():
        text = text.replace(damaged, original)
    return html.unescape(html.unescape(text))


def _mask_reference(match: re.Match) -> str:
    value = match.group(2)
    # Six plain letters only count as a reference when written in capitals.
    if value.isalpha() and not value.isupper():
        return match.group(0)
    return f"{match.group(1)}[ref]"


def mask_personal_data(text: str) -> str:
    """Hide contact details, booking references and private account names."""
    text = _URL.sub("[link]", text)
    text = _EMAIL.sub("[email]", text)
    text = _PHONE.sub("[phone]", text)
    text = _REFERENCE.sub(_mask_reference, text)
    text = _HANDLE.sub(lambda m: m.group(0) if m.group(1).lower() in AIRLINE_HANDLES else "@customer", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise(text: str) -> str:
    """Prepare a message for the vectorisers.

    Handles and airline names are removed so a model cannot learn "this airline
    is usually negative". Negations stay: they carry sentiment.
    """
    text = html.unescape(text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = re.sub(r"\[(?:link|email|phone|ref)\]", " ", text)
    text = _HANDLE.sub(" ", text).lower()
    text = text.replace("’", "'").replace("'", "").replace("#", " ")
    text = _BRANDS.sub(" ", text)
    text = _NUMBER.sub(" num ", text)
    text = _ELONGATED.sub(r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def has_words(text: str) -> bool:
    """True when at least one real word is left after normalisation."""
    return bool(re.search(r"[^\W\d_]{2,}", normalise(text).replace("num", " ")))
