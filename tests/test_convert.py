# Author: Sidhaarth Shree
"""Other table formats are converted to CSV before the upload checks (app/api/convert.py)."""
import datetime
import io
import json

import pandas as pd
import pytest

from app.api.convert import ConvertError, to_csv
from app.api.uploads import UploadError, read_upload

LIMIT = 5 * 1024 * 1024


def excel_bytes(sheets, engine="openpyxl"):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine=engine) as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def test_csv_passes_through_unchanged():
    data = b"a,b\n1,2\n"
    out, name, notes = to_csv(data, "t.csv", LIMIT)
    assert out == data and name == "t.csv" and notes == []


def test_excel_becomes_a_text_table():
    frame = pd.DataFrame({"city": ["Pune", "Delhi"], "pop": [3.5, 31], "day": [datetime.datetime(2020, 1, 2), datetime.datetime(2020, 3, 4)]})
    df = read_upload(excel_bytes({"Sheet1": frame}), "cities.xlsx", LIMIT)
    assert list(df.columns) == ["city", "pop", "day"]
    assert df.loc[0].tolist() == ["Pune", "3.5", "2020-01-02"]
    assert df.loc[1, "pop"] == "31"            # a whole number stays "31", not "31.0"
    assert df.attrs["notes"] == ["cities.xlsx was converted to CSV before cleaning."]


def test_excel_with_several_sheets_uses_the_first_with_data_and_says_so():
    sheets = {"empty": pd.DataFrame(), "data": pd.DataFrame({"a": ["x"], "b": ["y"]}), "other": pd.DataFrame({"c": [1], "d": [2]})}
    df = read_upload(excel_bytes(sheets), "book.xlsx", LIMIT)
    assert list(df.columns) == ["a", "b"]
    assert any("3 sheets" in n and "data" in n for n in df.attrs["notes"])


def test_excel_without_data_is_refused():
    with pytest.raises(UploadError, match="no data"):
        read_upload(excel_bytes({"Sheet1": pd.DataFrame()}), "nothing.xlsx", LIMIT)


def test_corrupted_excel_gives_a_message_not_a_trace():
    with pytest.raises(UploadError, match="could not be read as a spreadsheet"):
        read_upload(b"this is not a workbook", "broken.xlsx", LIMIT)


def test_json_records_and_columns_and_lines():
    records = [{"a": 1, "b": "x", "c": None}, {"a": 2, "b": "y", "c": True}]
    for name, payload in (("r.json", json.dumps(records)), ("c.json", json.dumps({"a": [1, 2], "b": ["x", "y"], "c": [None, True]})),
                          ("l.jsonl", "\n".join(json.dumps(r) for r in records))):
        df = read_upload(payload.encode(), name, LIMIT)
        assert list(df.columns) == ["a", "b", "c"], name
        assert df.loc[0].tolist() == ["1", "x", ""], name
        assert df.loc[1, "c"] == "true", name


def test_json_that_is_not_a_table_is_refused():
    with pytest.raises(UploadError, match="list of records"):
        read_upload(b"[1, 2, 3]", "bad.json", LIMIT)
    with pytest.raises(UploadError, match="not valid JSON"):
        read_upload(b"{oops", "bad.json", LIMIT)


def test_tsv_is_read_as_tab_separated():
    df = read_upload(b"a\tb\n1\t2\n", "t.tsv", LIMIT)
    assert list(df.columns) == ["a", "b"] and df.loc[0].tolist() == ["1", "2"]


def test_parquet_round_trip():
    pytest.importorskip("pyarrow")
    buffer = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": ["x", None]}).to_parquet(buffer)
    df = read_upload(buffer.getvalue(), "t.parquet", LIMIT)
    assert df.loc[0].tolist() == ["1", "x"] and df.loc[1, "b"] == ""


def test_unknown_type_names_what_is_supported():
    with pytest.raises(ConvertError, match="Excel"):
        to_csv(b"x", "photo.png", LIMIT)


def test_conversion_note_reaches_the_job(tmp_path):
    from tests.test_job_api import client
    c = client(tmp_path)
    data = excel_bytes({"Sheet1": pd.DataFrame({"a": ["x", "y"], "b": ["1", "2"]})})
    r = c.post("/jobs", files={"file": ("t.xlsx", data)}, data={"mode": "review"})
    assert r.status_code == 200, r.text
    job = c.get(f"/jobs/{r.json()['job_id']}").json()
    assert any("converted to CSV" in w for w in job["warnings"])
