# Author: Jashan Tiwari
"""Unit tests for src/service/upload_checks.py (CSV upload parsing and validation)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.service.upload_checks import read_table  # noqa: E402

MAX_BYTES = 1024 * 1024  # 1 MiB for tests


def _assert_all_strings(df: pd.DataFrame) -> None:
    """Verify every column has string dtype and every cell is a Python str."""
    for col in df.columns:
        assert pd.api.types.is_string_dtype(df[col]), f"Column {col!r} is not string dtype: {df[col].dtype}"
        for val in df[col]:
            assert type(val) is str, f"Cell {val!r} has type {type(val)}, expected str"


# ---- Supported delimiters -----------------------------------------------------------------


def test_read_table_comma_delimiter():
    raw = b"id,name,score,note\n001,Alice,95.0,NA\n002,Bob,,nan\n"
    df = read_table(raw, "sample.csv", MAX_BYTES)
    assert list(df.columns) == ["id", "name", "score", "note"]
    assert len(df) == 2
    assert df.loc[0, "id"] == "001"
    assert df.loc[0, "note"] == "NA"
    assert df.loc[1, "score"] == ""
    assert df.loc[1, "note"] == "nan"
    _assert_all_strings(df)


def test_read_table_semicolon_delimiter():
    raw = b"city;country;population\nBerlin;Germany;3645000\nMunich;Germany;1472000\n"
    df = read_table(raw, "cities.csv", MAX_BYTES)
    assert list(df.columns) == ["city", "country", "population"]
    assert df.loc[0, "city"] == "Berlin"
    assert df.loc[1, "population"] == "1472000"
    _assert_all_strings(df)


def test_read_table_tab_delimiter():
    raw = b"flight\torigin\tdest\nAA-100\tORD\tLAX\nUA-200\tSFO\tJFK\n"
    df = read_table(raw, "flights.csv", MAX_BYTES)
    assert list(df.columns) == ["flight", "origin", "dest"]
    assert df.loc[1, "dest"] == "JFK"
    _assert_all_strings(df)


def test_read_table_pipe_delimiter():
    raw = b"team|stadium|season\nBayern|Allianz_Arena|2012\nDortmund|Signal_Iduna|2013\n"
    df = read_table(raw, "soccer.csv", MAX_BYTES)
    assert list(df.columns) == ["team", "stadium", "season"]
    assert df.loc[0, "stadium"] == "Allianz_Arena"
    _assert_all_strings(df)


# ---- Supported encodings ------------------------------------------------------------------


def test_read_table_utf8_without_bom():
    raw = "name,city\nŁukasz,Kraków\nRenée,Zürich\n".encode("utf-8")
    df = read_table(raw, "utf8.csv", MAX_BYTES)
    assert df.loc[0, "name"] == "Łukasz"
    assert df.loc[1, "city"] == "Zürich"
    _assert_all_strings(df)


def test_read_table_utf8_with_bom():
    raw = "id,state\n1,Baden-Württemberg\n2,Bayern\n".encode("utf-8-sig")
    assert raw.startswith(b"\xef\xbb\xbf")
    df = read_table(raw, "utf8_bom.csv", MAX_BYTES)
    # BOM must be stripped from the first column name
    assert list(df.columns) == ["id", "state"]
    assert df.loc[0, "state"] == "Baden-Württemberg"
    _assert_all_strings(df)


def test_read_table_windows_1252():
    # Uses CP1252-specific bytes: Euro sign (€ = \x80) and smart quotes (“ ” = \x93 \x94)
    raw = "item,price,quote\nCoffee,€4.50,“Fresh”\nTea,£3.00,Classic\n".encode("cp1252")
    df = read_table(raw, "win1252.csv", MAX_BYTES)
    assert df.loc[0, "price"] == "€4.50"
    assert df.loc[0, "quote"] == "“Fresh”"
    assert df.loc[1, "price"] == "£3.00"
    _assert_all_strings(df)


def test_read_table_latin1():
    raw = "name,city\nJosé,São Paulo\nFrançois,München\n".encode("iso-8859-1")
    df = read_table(raw, "latin1.csv", MAX_BYTES)
    assert df.loc[0, "name"] == "José"
    assert df.loc[1, "city"] == "München"
    _assert_all_strings(df)


# ---- Quoted fields with commas, escaped quotes, and newlines ------------------------------


def test_read_table_quoted_fields_commas_and_newlines():
    raw = (
        b'id,brewery,notes\n'
        b'1,"Brewery, Inc.","Light, crisp\nwith citrus"\n'
        b'2,"He said ""Best""","No commas"\n'
    )
    df = read_table(raw, "quoted.csv", MAX_BYTES)
    assert len(df) == 2
    assert df.loc[0, "brewery"] == "Brewery, Inc."
    assert df.loc[0, "notes"] == "Light, crisp\nwith citrus"
    assert df.loc[1, "brewery"] == 'He said "Best"'
    _assert_all_strings(df)


# ---- Error cases and plain user-facing messages -------------------------------------------


@pytest.mark.parametrize("bad_name", ["fixtures.xlsx", "table.xls", "data.json", "rows.parquet", "noext"])
def test_read_table_rejects_non_csv_extension(bad_name: str):
    raw = b"a,b\n1,2\n"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, bad_name, MAX_BYTES)
    msg = str(exc_info.value)
    assert "not a CSV file" in msg
    assert bad_name in msg


def test_read_table_rejects_size_limit_exceeded():
    raw = b"a,b\n1,2\n3,4\n"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, "big.csv", max_bytes=10)
    msg = str(exc_info.value)
    assert "too large" in msg
    assert "big.csv" in msg


def test_read_table_rejects_empty_and_whitespace_only_files():
    for empty_bytes in (b"", b"   \n\t\r\n"):
        with pytest.raises(ValueError) as exc_info:
            read_table(empty_bytes, "empty.csv", MAX_BYTES)
        assert "empty" in str(exc_info.value).lower()


def test_read_table_rejects_header_only_file():
    raw = b"col_a,col_b,col_c\n"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, "header_only.csv", MAX_BYTES)
    msg = str(exc_info.value)
    assert "no data rows" in msg.lower()


def test_read_table_rejects_single_column_or_unsupported_delimiter():
    # Uses caret '^' delimiter -> appears as single column
    raw = b"col_a^col_b^col_c\n1^2^3\n4^5^6\n"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, "caret.csv", MAX_BYTES)
    msg = str(exc_info.value)
    assert "one column" in msg.lower() or "delimiter" in msg.lower()


def test_read_table_rejects_empty_column_name():
    raw = b"id,,city\n1,x,Austin\n"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, "bad_header.csv", MAX_BYTES)
    msg = str(exc_info.value)
    assert "empty column name" in msg.lower()


def test_read_table_rejects_duplicate_column_names():
    raw = b"id,city,city\n1,Austin,TX\n"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, "dup_header.csv", MAX_BYTES)
    msg = str(exc_info.value)
    assert "duplicate column" in msg.lower()
    assert "city" in msg


def test_read_table_rejects_binary_payload():
    raw = b"\x00\x01\x02\x03\x04\x05not_a_csv"
    with pytest.raises(ValueError) as exc_info:
        read_table(raw, "fake.csv", MAX_BYTES)
    msg = str(exc_info.value)
    assert "binary" in msg.lower() or "csv" in msg.lower()
