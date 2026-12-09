"""Turning other table formats into CSV before the upload checks run.

Author: Sidhaarth Shree

People keep tables in Excel, JSON and similar files. Instead of sending them away with "save it as CSV", the job API
converts the file itself and then treats it like any other CSV upload. Everything is converted to text, because the
pipeline reads every value as text.

Supported: .csv, .tsv, .txt (delimited text), .xlsx, .xlsm, .xls, .ods (first sheet that has data),
.json (a list of records, or a dict of columns), .jsonl and .ndjson (one record per line), .parquet.
The Excel, ODS and Parquet readers need openpyxl, xlrd, odfpy and pyarrow; if one is missing the user gets a clear
message instead of an error trace.
"""
from __future__ import annotations

import datetime
import io
import json
import os
from typing import List, Tuple

import pandas as pd


class ConvertError(ValueError):
    """The file cannot be turned into a table; the message is worded for the user."""


TEXT_TABLES = (".csv", ".tsv", ".txt")
SPREADSHEETS = (".xlsx", ".xlsm", ".xls", ".ods")
JSON_TABLES = (".json", ".jsonl", ".ndjson")
SUPPORTED = TEXT_TABLES + SPREADSHEETS + JSON_TABLES + (".parquet",)
SUPPORTED_TEXT = "CSV, TSV, Excel (.xlsx, .xls), OpenDocument (.ods), JSON, JSON Lines or Parquet"


def cell_text(value) -> str:
    """One value as the text a CSV would hold."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, pd.Timestamp) or isinstance(value, datetime.datetime):
        if value.hour == 0 and value.minute == 0 and value.second == 0 and value.microsecond == 0:
            return value.strftime("%Y-%m-%d")
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.time):
        return value.strftime("%H:%M:%S")
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def frame_to_csv(frame: pd.DataFrame) -> bytes:
    """A frame with every value as text, as UTF-8 CSV bytes."""
    text = frame.copy()
    text.columns = [cell_text(c) for c in text.columns]
    for column in text.columns:
        text[column] = [cell_text(v) for v in text[column]]
    return text.to_csv(index=False).encode("utf-8")


def _drop_empty_edges(rows: List[List[str]]) -> List[List[str]]:
    """Spreadsheets often carry empty rows and columns around the table; drop the ones that are entirely empty."""
    rows = [r for r in rows if any(v != "" for v in r)]
    if not rows:
        return rows
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [i for i in range(width) if any(r[i] != "" for r in rows)]
    return [[r[i] for i in keep] for r in rows]


MAX_UNPACKED = 300 * 1024 * 1024   # an .xlsx or .ods is a zip; refuse one that unpacks to more than this
MAX_MEMBERS = 5000


def _check_zip(data: bytes, name: str) -> None:
    """Refuse zip bombs before a reader unpacks them into memory."""
    import zipfile

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
    except zipfile.BadZipFile as e:
        raise ConvertError(f"Upload failed. {name} could not be read as a spreadsheet (it is not a valid file).") from e
    if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise ConvertError(f"Upload failed. {name} unpacks to more data than this server accepts. Save it as CSV.")


def _from_spreadsheet(data: bytes, name: str, extension: str) -> Tuple[bytes, List[str]]:
    engines = {".xlsx": "openpyxl", ".xlsm": "openpyxl", ".xls": "xlrd", ".ods": "odf"}
    if extension != ".xls":
        _check_zip(data, name)
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object,
                               keep_default_na=False, engine=engines[extension])
    except ImportError:
        raise ConvertError(f"Upload failed. This server cannot read {extension} files. Save {name} as CSV and try again.")
    except Exception as e:  # corrupted, password protected or the wrong format; the readers raise many types
        raise ConvertError(f"Upload failed. {name} could not be read as a spreadsheet ({type(e).__name__}). "
                           "If it is password protected, remove the password or save it as CSV.") from e
    notes: List[str] = []
    chosen = None
    for sheet_name, frame in sheets.items():
        rows = _drop_empty_edges([[cell_text(v) for v in row] for row in frame.values.tolist()])
        if rows and chosen is None:
            chosen = (str(sheet_name), rows)
    if chosen is None:
        raise ConvertError(f"Upload failed. {name} has no data in any sheet.")
    if len(sheets) > 1:
        notes.append(f"{name} has {len(sheets)} sheets. Only the first one with data, \"{chosen[0]}\", was cleaned.")
    return _to_csv_text(chosen[1]), notes


def _to_csv_text(rows: List[List[str]]) -> bytes:
    """Rows of text (the first is the header) as UTF-8 CSV bytes, written by the csv module so quoting is correct."""
    import csv
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def _from_json(data: bytes, name: str, extension: str) -> bytes:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ConvertError(f"Upload failed. {name} is not UTF-8 text. Save it as UTF-8 JSON and try again.")
    try:
        if extension in (".jsonl", ".ndjson"):
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            records = json.loads(text)
    except ValueError as e:
        raise ConvertError(f"Upload failed. {name} is not valid JSON ({e}).") from e
    if isinstance(records, dict):
        # either {"column": [values]} or {"data": [records]} or one record
        if all(isinstance(v, list) for v in records.values()) and records:
            lengths = {len(v) for v in records.values()}
            if len(lengths) == 1:
                records = [dict(zip(records.keys(), values)) for values in zip(*records.values())]
            else:
                raise ConvertError(f"Upload failed. The columns in {name} have different lengths.")
        else:
            lists = [v for v in records.values() if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)]
            records = lists[0] if len(lists) == 1 else [records]
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ConvertError(f"Upload failed. {name} must hold a list of records, one object per row.")
    frame = pd.json_normalize(records, max_level=0)  # nested values stay as JSON text in their cell
    return frame_to_csv(frame)


def _from_parquet(data: bytes, name: str) -> bytes:
    """Read in batches and stop as soon as the decoded data passes MAX_UNPACKED (Parquet compresses repeated values
    so well that a small file can decode to many gigabytes)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise ConvertError(f"Upload failed. This server cannot read Parquet files. Save {name} as CSV and try again.")
    try:
        f = pq.ParquetFile(io.BytesIO(data))
        batches, size = [], 0
        for batch in f.iter_batches(batch_size=10000):
            size += batch.nbytes
            if size > MAX_UNPACKED:
                raise ConvertError(f"Upload failed. {name} unpacks to more data than this server accepts. Save it as CSV.")
            batches.append(batch)
        frame = pa.Table.from_batches(batches, schema=f.schema_arrow).to_pandas()
    except ConvertError:
        raise
    except Exception as e:
        raise ConvertError(f"Upload failed. {name} could not be read as a Parquet file ({type(e).__name__}).") from e
    return frame_to_csv(frame)


def to_csv(data: bytes, filename: str, max_bytes: int) -> Tuple[bytes, str, List[str]]:
    """(CSV bytes, the name with a .csv ending, notes for the user). A CSV passes through unchanged."""
    name = os.path.basename(filename or "table.csv") or "table.csv"
    stem, extension = os.path.splitext(name)
    extension = extension.lower()
    if extension not in SUPPORTED:
        raise ConvertError(f"Upload failed. {name} is not a supported file. Use {SUPPORTED_TEXT}.")
    if len(data) == 0:
        raise ConvertError(f"Upload failed. {name} is empty.")
    if len(data) > max_bytes:
        raise ConvertError(f"Upload failed. {name} is over {max_bytes // (1024 * 1024)} MB.")
    if extension == ".csv":
        return data, name, []
    notes: List[str] = []
    if extension in (".tsv", ".txt"):
        converted = data  # delimited text; the upload checks find the delimiter
    elif extension in SPREADSHEETS:
        converted, notes = _from_spreadsheet(data, name, extension)
    elif extension in JSON_TABLES:
        converted = _from_json(data, name, extension)
    else:
        converted = _from_parquet(data, name)
    notes.insert(0, f"{name} was converted to CSV before cleaning.")
    return converted, stem + ".csv", notes
