"""Turning an uploaded file into a table.

Author: Sidhaarth Shree

Upload handling (delimiters, encodings, size limit, empty columns) is Jashan's M6 task. When his module exists it is
used: `src/service/upload_checks.py` with `read_table(data: bytes, filename: str, max_bytes: int) -> pandas.DataFrame`
that raises `UploadError` (or ValueError) with a message for the user. Until then the basic checks below are used.
Every value is read as text, as in the pipeline (`dtype=str, keep_default_na=False`).
"""
from __future__ import annotations

import csv
import io
import importlib
from typing import Callable, Optional

import pandas as pd

from .convert import ConvertError, to_csv


class UploadError(ValueError):
    """A problem with the uploaded file, worded for the user."""


def _plugin() -> Optional[Callable]:
    try:
        mod = importlib.import_module("src.service.upload_checks")
    except ImportError:
        return None
    return getattr(mod, "read_table", None)


def basic_read(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame:
    name = filename or "table.csv"
    if not name.lower().endswith(".csv"):
        raise UploadError(f"Upload failed. {name} is not a CSV file. Save it as CSV and try again.")
    if len(data) == 0:
        raise UploadError(f"Upload failed. {name} is empty.")
    if len(data) > max_bytes:
        raise UploadError(f"Upload failed. {name} is over {max_bytes // (1024 * 1024)} MB.")
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text.splitlines() else ""
    try:
        delimiter = csv.Sniffer().sniff(first, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False, engine="python")
    except Exception as e:  # pandas raises several types for malformed files
        raise UploadError(f"Upload failed. {name} could not be read as a table ({type(e).__name__}).") from e
    if df.shape[1] < 2:
        raise UploadError(f"Upload failed. {name} has only one column. Check the delimiter.")
    if len(df) == 0:
        raise UploadError(f"Upload failed. {name} has a header but no rows.")
    df.columns = [str(c).strip() or f"column_{i + 1}" for i, c in enumerate(df.columns)]
    if len(set(df.columns)) != len(df.columns):
        raise UploadError(f"Upload failed. {name} has two columns with the same name.")
    return df.reset_index(drop=True)


def read_upload(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame:
    """The table in the upload, or UploadError with a message for the user.

    Files that are not CSV (Excel, JSON, Parquet, ...) are converted to CSV first (convert.py), then checked like any
    other CSV. What the conversion did is kept in df.attrs["notes"] so the job can show it to the user."""
    try:
        data, filename, notes = to_csv(data, filename, max_bytes)
    except ConvertError as e:
        raise UploadError(str(e)) from e
    plugin = _plugin()
    try:
        df = basic_read(data, filename, max_bytes) if plugin is None else plugin(data, filename, max_bytes)
    except UploadError:
        raise
    except ValueError as e:
        raise UploadError(str(e)) from e
    df.attrs["notes"] = notes
    return df
