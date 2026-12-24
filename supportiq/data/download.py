"""Download the raw dataset and verify it before use."""

import hashlib
import urllib.request
from pathlib import Path

from supportiq import config


class DatasetError(RuntimeError):
    """The raw dataset is missing or does not match the expected file."""


def verify(content: bytes) -> bool:
    return hashlib.sha256(content).hexdigest() == config.RAW_SHA256


def download(target: Path = config.RAW_PATH) -> Path:
    """Fetch the raw CSV unless a verified copy already exists."""
    if target.exists():
        if verify(target.read_bytes()):
            return target
        raise DatasetError(f"{target} does not match the expected checksum. Delete it and retry.")

    errors = []
    for url in config.RAW_URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
        except OSError as error:
            errors.append(f"{url}: {error}")
            continue
        if verify(content):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return target
        errors.append(f"{url}: checksum mismatch")
    raise DatasetError(
        "Could not download the dataset. Get Tweets.csv from "
        f"{config.DATASET_PAGE} and save it to {target}.\n" + "\n".join(errors)
    )
