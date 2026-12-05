# Author: Jashan Tiwari
"""CSV upload validation and parsing for the ContextGuard web API."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

SUPPORTED_DELIMITERS = (",", ";", "\t", "|")
DELIMITER_NAMES = {
    ",": "comma (,)",
    ";": "semicolon (;)",
    "\t": "tab",
    "|": "pipe (|)",
}
ALLOWED_EXTENSIONS = {".csv"}
# C0 control chars except tab (\x09), LF (\x0a), CR (\x0d)
_DISALLOWED_CONTROL_BYTES = bytes(
    b for b in range(0x20) if b not in (0x09, 0x0A, 0x0D)
)


def _display_name(filename: str) -> str:
    """Return safe display basename without any directory components."""
    clean_name = Path(filename.strip()).name if filename and filename.strip() else "file"
    return clean_name or "file"


def _decode_csv_bytes(data: bytes, basename: str) -> str:
    """Decode raw CSV bytes using UTF-8 (BOM/no-BOM), Windows-1252, or Latin-1.

    Rejects NUL bytes, binary signatures, and control-character payloads that
    cannot represent valid plain-text tabular data.
    """
    if b"\x00" in data or any(b in data for b in _DISALLOWED_CONTROL_BYTES):
        raise ValueError(
            f"Upload failed. {basename} appears to be a binary or corrupted file, "
            "not a plain-text CSV. Export it as UTF-8 CSV and try again."
        )

    # 1. UTF-8 with BOM
    if data.startswith(b"\xef\xbb\xbf"):
        try:
            return data.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Upload failed. {basename} has an invalid UTF-8 byte sequence. "
                "Save the file as UTF-8 CSV and try again."
            ) from exc

    # 2. UTF-8 without BOM
    try:
        return data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        pass

    # 3. Windows-1252 (handles smart quotes, dashes, Euro sign, Western European text)
    try:
        return data.decode("cp1252", errors="strict")
    except UnicodeDecodeError:
        pass

    # 4. Latin-1 (ISO-8859-1) fallback; reject C1 undefined control bytes (0x80-0x9F)
    # because genuine ISO-8859-1 text does not contain C1 control characters.
    try:
        text = data.decode("iso-8859-1", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Upload failed. {basename} could not be decoded as UTF-8, "
            "Windows-1252, or Latin-1 text. Save it as UTF-8 CSV and try again."
        ) from exc

    if any(0x80 <= ord(ch) <= 0x9F for ch in text):
        raise ValueError(
            f"Upload failed. {basename} contains undecodable binary bytes. "
            "Save the file as UTF-8 CSV and try again."
        )
    return text


def _detect_delimiter(text: str, basename: str) -> str:
    """Auto-detect delimiter among comma, semicolon, tab, and pipe."""
    best_delim: Optional[str] = None
    best_score: Tuple[int, int, int, int] = (-1, -1, -1, -1)

    for idx, delim in enumerate(SUPPORTED_DELIMITERS):
        try:
            reader = csv.reader(io.StringIO(text), delimiter=delim)
            rows = []
            for row in reader:
                if len(row) > 0:
                    rows.append(row)
                    if len(rows) >= 50:
                        break
        except csv.Error:
            continue

        if not rows:
            continue

        header_len = len(rows[0])
        if header_len < 2:
            continue

        data_sample = rows[1:]
        if not data_sample:
            uniform = 1
            matching_rows = 0
        else:
            matching_rows = sum(1 for r in data_sample if len(r) == header_len)
            uniform = 1 if matching_rows == len(data_sample) else 0

        # Prefer uniform multi-column splits, more matching rows, wider header, standard priority
        score = (uniform, matching_rows, header_len, -idx)
        if score > best_score:
            best_score = score
            best_delim = delim

    if best_delim is None:
        raise ValueError(
            f"Upload failed. {basename} has only one column or uses an unsupported delimiter. "
            "Use comma (,), semicolon (;), tab, or pipe (|) and include at least two columns."
        )

    return best_delim


def _validate_header_and_rows(
    rows: List[List[str]], basename: str, delimiter: str
) -> Tuple[List[str], List[List[str]]]:
    """Validate header names and non-empty data rows."""
    if not rows:
        raise ValueError(
            f"Upload failed. {basename} is empty. "
            "Upload a CSV file with a header row and at least one data row."
        )

    header = rows[0]
    if len(header) < 2:
        raise ValueError(
            f"Upload failed. {basename} has only one column or uses an unsupported delimiter. "
            "Use comma (,), semicolon (;), tab, or pipe (|) and include at least two columns."
        )

    # Check empty column names
    for col_idx, col_name in enumerate(header):
        if col_name.strip() == "":
            raise ValueError(
                f"Upload failed. {basename} has an empty column name in column {col_idx + 1}. "
                "Name every column in the header row and try again."
            )

    # Check duplicate column names
    seen = set()
    duplicates = []
    for col_name in header:
        if col_name in seen and col_name not in duplicates:
            duplicates.append(col_name)
        seen.add(col_name)
    if duplicates:
        dup_str = ", ".join(repr(d) for d in duplicates)
        raise ValueError(
            f"Upload failed. {basename} has duplicate column name(s): {dup_str}. "
            "Make every column name unique and try again."
        )

    data_rows = [r for r in rows[1:] if len(r) > 0]
    if not data_rows:
        raise ValueError(
            f"Upload failed. {basename} has a header row but no data rows. "
            "Add at least one row of data and try again."
        )

    expected_cols = len(header)
    for row_idx, row in enumerate(data_rows, start=2):
        if len(row) != expected_cols:
            delim_label = DELIMITER_NAMES.get(delimiter, repr(delimiter))
            raise ValueError(
                f"Upload failed. Row {row_idx} of {basename} has {len(row)} values "
                f"(expected {expected_cols} using {delim_label} delimiter). "
                "Check for unescaped quotes or missing separators."
            )

    return header, data_rows


def read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame:
    """Read and validate an uploaded CSV file into an all-string DataFrame.

    Args:
        data: Raw file bytes uploaded by the user.
        filename: Uploaded filename (used for extension check and user messages).
        max_bytes: Maximum allowed payload size in bytes.

    Returns:
        A pandas DataFrame where every column has string dtype and every cell is
        a Python ``str`` (no automatic NaN coercion).

    Raises:
        ValueError: With a plain, user-facing explanation on any invalid input.
    """
    if not filename or not filename.strip():
        raise ValueError("Upload failed. No filename was provided. Choose a CSV file and try again.")

    basename = _display_name(filename)
    ext = Path(basename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Upload failed. {basename} is not a CSV file. Save it as CSV and try again."
        )

    if len(data) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        size_desc = f"{max_mb:.1f} MB" if max_mb >= 1 else f"{max_bytes:,} bytes"
        raise ValueError(
            f"Upload failed. {basename} is too large ({len(data):,} bytes). "
            f"Maximum allowed size is {size_desc}."
        )

    if len(data) == 0 or not data.strip():
        raise ValueError(
            f"Upload failed. {basename} is empty. "
            "Upload a CSV file with a header row and at least one data row."
        )

    text = _decode_csv_bytes(data, basename)
    if not text.strip():
        raise ValueError(
            f"Upload failed. {basename} is empty. "
            "Upload a CSV file with a header row and at least one data row."
        )

    delimiter = _detect_delimiter(text, basename)

    try:
        parsed_rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error as exc:
        raise ValueError(
            f"Upload failed. {basename} could not be parsed as CSV ({exc}). "
            "Check for unclosed quotes and try again."
        ) from exc

    # Strip leading completely empty lines before header check while preserving row data
    while parsed_rows and len(parsed_rows[0]) == 0:
        parsed_rows.pop(0)

    header, data_rows = _validate_header_and_rows(parsed_rows, basename, delimiter)

    df = pd.DataFrame(data_rows, columns=header, dtype=str)
    return df
