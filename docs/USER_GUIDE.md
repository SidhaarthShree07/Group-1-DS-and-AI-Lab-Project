# ContextGuard User Guide

ContextGuard helps you inspect and clean dirty CSV tables with confidence-gated AI proposals, transparent verification states, and full human control over every cell change.

---

## 1. Preparing and Uploading a CSV Table

You can either select one of the built-in demo tables (`Beers`, `Soccer`, `Billionaire`) or upload your own CSV file (`POST /jobs`). All uploads are validated by `src/service/upload_checks.py` before a cleaning job begins.

### Upload Requirements
- **File extension:** `.csv` only. Excel workbooks (`.xlsx`, `.xls`), JSON, and Parquet files are rejected—save spreadsheets as CSV first.
- **File size limit:** Must not exceed the configured server upload limit (`max_bytes`).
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
- **Structure & headers:**
  - At least **2 columns** and at least **1 data row** (empty files and header-only files are rejected).
  - Every column must have a **non-empty** and **unique** header name.
  - Every data row must match the column count of the header row.

### Common Upload Error Messages
If an uploaded file violates any check above, the API returns HTTP `400` with a plain message explaining how to fix it:
- `"Upload failed. fixtures.xlsx is not a CSV file. Save it as CSV and try again."`
- `"Upload failed. empty.csv is empty. Upload a CSV file with a header row and at least one data row."`
- `"Upload failed. header_only.csv has a header row but no data rows. Add at least one row of data and try again."`
- `"Upload failed. single.csv has only one column or uses an unsupported delimiter. Use comma (,), semicolon (;), tab, or pipe (|) and include at least two columns."`
- `"Upload failed. bad_header.csv has an empty column name in column 2. Name every column in the header row and try again."`
- `"Upload failed. dup.csv has duplicate column name(s): 'city'. Make every column name unique and try again."`

---

## 2. Choosing a Repair Mode

When starting a cleaning job, select one of three operational repair modes:

| Mode | What is applied automatically? | When should you use it? |
|---|---|---|
| **Review only** *(Default for any new table)* | **Nothing** is modified automatically. Every proposed repair is staged for human inspection. | Recommended default for any unseen table, high-stakes records (medical, finance), or ultra-low-error tables. |
| **Verified only** | Applies **only** repairs confirmed by independent deterministic rules (`configs/validation/*.yaml`). All other proposals go to review. | Use when you supply domain validation rules (formats, allowed sets, functional dependencies) and want zero unverified edits. |
| **Automatic** | Applies both **verified** repairs and high-confidence **not verified** repairs above the confidence gate ($P(\text{error}) \ge 0.8$ and $P_{\min}(\text{repair}) \ge 0.9$). | Use only when the table passes the pre-repair table checks below and contains context-recoverable errors (~4%–40% error rate). |

---

## 3. Understanding Pre-Repair Table-Check Warnings

Before any repair is applied automatically, ContextGuard runs label-free checks on the uploaded table and candidate predictions (`GET /jobs/{job_id}` -> `warnings`):

1. **Estimated error rate (EM prior estimate):** Estimates the table's error prevalence without ground-truth labels. On very clean tables ($\approx 0.5\%$ errors, such as Restaurant), even a small number of false flags can outnumber real errors, so ContextGuard warns against automatic mode and recommends **Review only**.
2. **Candidate flag share & D2 column concentration:** Measures what fraction of cells the detectors flagged and whether a pattern detector is firing on most cells of a single text/name column (the D2 fire rate). High concentration triggers filtering so unique names are not over-flagged.
3. **In-column reference support:** Checks the share of proposed repairs whose values already appear elsewhere in the same column, warning when the model is proposing values without in-table evidence.

---

## 4. Interpreting Cell Repair States

After a job finishes, every flagged cell appears with its original value (`old_value`), proposed repair (`new_value`), confidence scores (`p_error`, `p_repair_min`), supporting context/rule trace (`evidence`), and one of three states:

- **`verified`**: The model proposed the repair above the confidence threshold **and** independent validation rules confirm the new value (resolving a rule/format check or functional dependency violation).
- **`not verified`**: The model proposed the repair with high confidence ($P_{\min} \ge 0.9$), **but no independent validation rule covers that column or table**. ContextGuard never labels an unruled repair as `verified`.
- **`needs review`**: Withheld for human decision because model confidence is below the repair gate, the proposal breaks a validation rule, or entity rows disagree strongly (contested column). Never applied automatically.

---

## 5. Reviewing Repairs and Downloading Outputs

### Reviewing Cells in the UI
Inspect each flagged cell alongside its `old_value`, `new_value`, confidence, and `evidence`, then record a decision (`accepted` or `rejected` via `POST /jobs/{job_id}/decisions`):
- **Accept (`accepted`)**: Writes `new_value` into the downloadable cleaned CSV.
- **Reject (`rejected`)**: Preserves `old_value` untouched in the cleaned CSV.

### Downloading Results
Once your job completes (and optionally after submitting review decisions), download three files (`GET /jobs/{job_id}/download`):
1. **Cleaned CSV (`file=cleaned`)**: The repaired table reflecting auto-applied edits (per selected mode) plus all human-accepted repairs, preserving non-modified formatting and types.
2. **Change Log (`file=changes`)**: Complete audit log listing every modified `(row, column)`, `old_value`, `new_value`, repair `state`, confidence scores, and rule/decision outcome so any edit can be traced or reverted.
3. **Review List (`file=review`)**: All cells in `needs review` (or unreviewed proposals in `Review only` mode) for offline team sign-off.
