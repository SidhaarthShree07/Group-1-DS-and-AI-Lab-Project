# ContextGuard User Guide

ContextGuard helps you inspect and clean dirty tables (CSV, Excel, JSON or Parquet) with confidence-gated AI proposals, clear verification states, and full control over every cell change.

---

## 1. Preparing and Uploading a Table (and Optional Rule File)

You can either select one of the built-in demo tables (`Beers`, `Soccer`, `Billionaire`) or upload your own table. A file that is not a CSV is converted to CSV first. If you have domain validation rules for your table, you can also optionally upload a matching `.yaml` rule file alongside your CSV (required for `Verified only` mode and rule-confirmed `verified` repairs; follows the schema in `configs/validation/*.yaml`). Every uploaded table is checked before a cleaning job begins.

### Upload Requirements
- **File type:** CSV (`.csv`, `.tsv`, `.txt`), Excel (`.xlsx`, `.xlsm`, `.xls`), OpenDocument (`.ods`), JSON (a list of records or a dict of columns), JSON Lines (`.jsonl`, `.ndjson`) and Parquet. Anything other than CSV, TSV and text is converted to CSV on the server, with every value read as text, and the job shows a note that it was converted. An Excel or ODS file with several sheets uses the first sheet that has data, and the note says so. Password-protected or corrupted workbooks are rejected: remove the password or save the sheet as CSV. Other types (images, Word, PDF) are rejected.
- **File size limit:** Up to **20 MB** per uploaded file.
- **Supported encodings:**
  - UTF-8 (with or without BOM)
  - Windows-1252 (`cp1252`, including smart quotes and Western European punctuation)
  - Latin-1 (`iso-8859-1`)
  - Binary files or payloads with NUL/control bytes are rejected.
- **Supported delimiters (auto-detected):**
  - Comma (`,`)
  - Semicolon (`;`)
  - Tab (`\t`)
  - Pipe (`|`)
- **Quoted fields:** Standard quoted cells containing embedded delimiters, escaped quotes (`""`), and multi-line newlines are supported.
- **Blank lines:** Blank lines inside an uploaded CSV file are silently dropped during parsing (`read_table`), so row numbers in the cleaning results and change log can differ from physical line numbers in your original file.
- **Structure & headers:**
  - At least **2 columns** and at least **1 data row** (empty files and header-only files are rejected).
  - Every column must have a **non-empty** and **unique** header name.
  - Every data row must match the column count of the header row.

### Common Upload Error Messages
If an uploaded file violates any check above, the upload fails with a plain message explaining how to fix it:
- `"Upload failed. photo.png is not a supported file. Use CSV, TSV, Excel (.xlsx, .xls), OpenDocument (.ods), JSON, JSON Lines or Parquet."`
- `"Upload failed. big.csv is too large (...). Maximum allowed size is 20.0 MB."`
- `"Upload failed. empty.csv is empty. Upload a CSV file with a header row and at least one data row."`
- `"Upload failed. header_only.csv has a header row but no data rows. Add at least one row of data and try again."`
- `"Upload failed. single.csv has only one column or uses an unsupported delimiter. Use comma (,), semicolon (;), tab, or pipe (|) and include at least two columns."`
- `"Upload failed. bad_header.csv has an empty column name in column 2. Name every column in the header row and try again."`
- `"Upload failed. dup.csv has duplicate column name(s): 'city'. Make every column name unique and try again."`

---

## 2. Choosing a Repair Mode

When starting a cleaning job, choose one of three operational repair modes:

| Mode | What is applied automatically? | When should you use it? |
|---|---|---|
| **Safe mode** *(Default for any new table)* | **Nothing** is modified automatically. Every proposed repair is shown to you to accept or reject. | Default for any unseen table, high-stakes records (medical, finance), or very clean tables. |
| **Verified only** | Applies **only** repairs confirmed by independent validation rules from your uploaded `.yaml` rule file. All other proposals go to review. | Use when you supply domain validation rules (formats, allowed sets, functional dependencies) and want zero unverified edits. |
| **Automatic** | Applies both **verified** repairs and high-confidence **not verified** repairs above the confidence gate (P(error) >= 0.8 and P_min(repair) >= 0.9). | Use only when the table passes the validation-calibrated pre-repair table checks below. |

---

## 3. Understanding Pre-Repair Table-Check Warnings

Before any repair is applied automatically, ContextGuard runs label-free checks calibrated on the validation data and surfaces warnings in the table-check panel:

1. **Estimated error rate (EM prior estimate):** Estimates the table's error prevalence without ground-truth labels. On very clean tables (around 0.5% errors, such as Restaurant), even a small number of false flags can outnumber real errors, so ContextGuard warns against `Automatic` mode and recommends **Safe mode**.
2. **Candidate flag share & D2 column concentration:** Measures what fraction of cells the detectors flagged and whether a pattern detector is firing on most cells of a single text or name column (the D2 fire rate). High concentration triggers filtering so unique names are not over-flagged.
3. **In-column reference support:** Checks the share of proposed repairs whose values already appear elsewhere in the same column, warning when proposals lack in-table evidence.

These checks only **warn**; they never stop a job or refuse a table, and the decision stays with you. If they do not pass while `Automatic` is selected, only the repairs that a rule from your rule file confirms are applied, the results page shows a warning, and you choose: press **Apply the repairs that passed the gate** to apply the rest, or review the repairs one by one.

---

## 4. Interpreting Cell Repair States

After a job finishes, every flagged cell appears with its original value, proposed repair, confidence scores, supporting context or rule evidence, and one of three states:

- **`verified`**: The model proposed the repair above the confidence gate and an independent rule from your rule file confirms the new value.
- **`not verified`**: The model proposed the repair above the confidence gate (P_min(repair) >= 0.9), but no independent validation rule covers that column or table. ContextGuard never labels an unruled repair as `verified`.
- **`needs review`**: Withheld for human review because confidence is below the gate, the proposal fails a rule check, or entity rows disagree strongly. Never applied automatically.

---

## 5. Reviewing Repairs and Downloading Outputs

### Reviewing Cells in the UI
Inspect each flagged cell alongside its old value, proposed value, confidence, and evidence, then accept or reject each repair:
- **Accept**: Writes the proposed value into the downloadable cleaned CSV.
- **Reject**: Preserves the original value untouched in the cleaned CSV.

### Downloading Results
Once your job finishes (and after submitting any review decisions), download three files from the results view:
1. **Cleaned CSV**: The repaired table reflecting auto-applied edits (per selected mode) plus all human-accepted repairs, preserving untouched cells as strings.
2. **Change Log**: Complete audit log listing every modified `(row, column)`, old value, proposed value, repair state, confidence scores, and rule or decision outcome so any edit can be traced or reverted.
3. **Review List**: All cells needing review (or all pending proposals in `Safe mode`) for offline team sign-off.

---

## For Developers

The backend HTTP API enforces uploads with `src/service/upload_checks.py::read_table(data, filename, max_bytes)` (using the `20 MB` default upload limit on HTTP 400 validation failures), creates cleaning jobs via `POST /jobs`, exposes job status/warnings on `GET /jobs/{job_id}`, paginates cell states on `GET /jobs/{job_id}/cells`, saves user review actions via `POST /jobs/{job_id}/decisions`, and serves exports via `GET /jobs/{job_id}/download?file=cleaned|changes|review`.
