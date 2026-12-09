#!/usr/bin/env python3
"""Build the M5 report PDF from the Markdown source (M5), in the layout of the M4 report.

Author: Sidhaarth Shree

Converts `docs/milestones/M5/Milestone5_Report.md` to HTML (python-markdown with tables), adds the dark cover page,
and prints it to PDF with headless Chrome. A footer with the page number is stamped on every page but the cover
afterwards (PyMuPDF). The Markdown file stays the source: its first block (title and subtitle lines up to the first
horizontal rule) is replaced by the cover.

Usage: python scripts/build_report_pdf.py [--src <md>] [--out <pdf>] [--chrome <path to Chrome or Chromium>]
Requires: pip install markdown beautifulsoup4 pymupdf
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
import pymupdf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "docs" / "milestones" / "M5" / "Milestone5_Report.md"

NAVY, TEAL, AMBER, INK = "#121b2d", "#5adcc4", "#e8a33d", "#151c2a"

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Serif:wght@600;700&family=IBM+Plex+Mono:wght@400&display=swap');
@page {{ size: A4; margin: 17mm 17mm 18mm 17mm; }}
@page :first {{ margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ font-family: 'IBM Plex Sans', Carlito, Helvetica, Arial, sans-serif; font-size: 9.6pt; line-height: 1.5; color: {INK}; margin: 0; }}
.cover {{ position: relative; width: 210mm; height: 297mm; background: {NAVY}; color: #fff; page-break-after: always; overflow: hidden; }}
.cover .strip {{ position: absolute; left: 0; top: 0; bottom: 0; width: 5mm; background: {TEAL}; }}
.cover .inner {{ position: absolute; left: 20mm; right: 20mm; top: 36mm; }}
.cover .eyebrow {{ color: {TEAL}; font-size: 7.6pt; letter-spacing: 0.28em; font-weight: 600; text-transform: uppercase; }}
.cover h1 {{ font-family: 'IBM Plex Serif', Georgia, 'Times New Roman', serif; font-size: 44pt; font-weight: 700; color: #fbf7ec; margin: 12mm 0 5mm 0; line-height: 1.05; }}
.cover .sub {{ color: #c9d0dc; font-size: 13.5pt; line-height: 1.45; max-width: 140mm; }}
.cover .rule {{ width: 26mm; height: 1.1mm; background: {AMBER}; margin: 14mm 0 12mm 0; }}
.cover .cap {{ color: #93a0b5; font-size: 6.2pt; letter-spacing: 0.22em; text-transform: uppercase; margin-bottom: 3mm; }}
.cover .chips {{ display: flex; gap: 4mm; }}
.cover .chip {{ background: #1c2742; border-radius: 2mm; padding: 3.2mm 4.2mm; font-size: 8.4pt; color: #e7ebf3; width: 52mm; }}
.cover .chip b {{ display: block; font-size: 9.4pt; margin-bottom: 1.2mm; }}
.cover .chip.v b {{ color: {TEAL}; }} .cover .chip.n b {{ color: {AMBER}; }} .cover .chip.r b {{ color: #f08a7e; }}
.cover .foot {{ position: absolute; left: 20mm; right: 20mm; bottom: 20mm; font-size: 8pt; color: #aab3c2; line-height: 1.7; }}
.cover .foot b {{ color: #fff; font-weight: 600; }}
h2 {{ font-family: 'IBM Plex Serif', Georgia, 'Times New Roman', serif; font-size: 15pt; font-weight: 700; color: {INK}; margin: 20pt 0 8pt 0; padding-bottom: 4pt;
     border-bottom: 0.8pt solid #d9dde4; page-break-after: avoid; }}
h2 .n {{ color: {AMBER}; margin-right: 6pt; }}
h3 {{ font-size: 10.6pt; font-weight: 600; color: #0e7a63; margin: 13pt 0 4pt 0; page-break-after: avoid; }}
h4 {{ font-size: 9.6pt; font-weight: 600; margin: 10pt 0 3pt 0; page-break-after: avoid; }}
p {{ margin: 4pt 0 7pt 0; orphans: 3; widows: 3; }}
ul, ol {{ margin: 3pt 0 8pt 0; padding-left: 17pt; }}
li {{ margin-bottom: 3pt; }}
table {{ border-collapse: collapse; margin: 9pt 0 13pt 0; font-size: 8.2pt; line-height: 1.38; width: 100%; page-break-inside: avoid; }}
th {{ background: {NAVY}; color: #fff; font-weight: 600; text-align: left; padding: 5pt 7pt; border: 0; }}
td {{ padding: 4.6pt 7pt; border: 0; border-bottom: 0.6pt solid #e6e8ee; vertical-align: top; }}
tr:nth-child(even) td {{ background: #f6f7f2; }}
th.num, td.num {{ text-align: right; white-space: nowrap; }}
code {{ font-family: 'IBM Plex Mono', Menlo, Consolas, monospace; font-size: 8pt; background: #eef0f4; padding: 0.5pt 2.5pt; border-radius: 2pt; }}
pre {{ background: #eef0f4; padding: 7pt; font-size: 8pt; white-space: pre-wrap; page-break-inside: avoid; border-radius: 3pt; }}
pre code {{ background: none; padding: 0; }}
img {{ display: block; margin: 8pt auto 3pt auto; max-width: 100%; max-height: 220mm; page-break-inside: avoid; }}
div.fig {{ page-break-inside: avoid; break-inside: avoid; }}
p.caption {{ text-align: center; color: #4a5568; font-size: 8.4pt; margin: 2pt 0 14pt 0; }}
hr {{ display: none; }}
blockquote {{ margin: 6pt 0; padding: 3pt 11pt; border-left: 3pt solid {TEAL}; color: #39424e; background: #f6f7f2; }}
"""

NUM = re.compile(r"^[\s\d.,%+\-–×/()*$]*\d[\s\d.,%+\-–×/()*$]*$")

COVER = f"""
<section class="cover"><div class="strip"></div>
<div class="inner">
  <div class="eyebrow">DSAI Lab Project &nbsp;·&nbsp; Milestone 5</div>
  <h1>ContextGuard</h1>
  <div class="sub">Finding and repairing cell-level errors in tables. The final pipeline, evaluation on tables it has never seen, and analysis.</div>
  <div class="rule"></div>
  <div class="cap">Every repair is labelled by how it was checked</div>
  <div class="chips">
    <div class="chip v"><b>Verified</b>an independent rule confirms the repair</div>
    <div class="chip n"><b>Not verified</b>the model repaired it, no rule covers the column</div>
    <div class="chip r"><b>Needs review</b>the repair is withheld for a person</div>
  </div>
</div>
<div class="foot"><b>Sidhaarth Shree</b> · <b>Jashan</b> · <b>Sahilpreet</b> · <b>Aaradhya</b><br>
IIT Madras BS in Data Science and Applications · <b>Group 1</b><br>
Submitted <b>26 November 2026</b> · github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project</div>
</section>
"""


def style_html(html: str) -> str:
    """Number the section headings, right-align numeric columns (header included) and mark figure captions."""
    soup = BeautifulSoup(html, "html.parser")
    for h in soup.find_all("h2"):
        m = re.match(r"^(\d+)\.\s+(.*)$", h.get_text())
        if m:
            h.clear()
            num = soup.new_tag("span", attrs={"class": "n"})
            num.string = m.group(1)
            h.append(num)
            h.append(m.group(2))
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        ncols = max(len(r.find_all(["td", "th"])) for r in rows)
        for c in range(ncols):
            cells = [r.find_all(["td", "th"])[c] for r in rows[1:] if len(r.find_all(["td", "th"])) > c]
            filled = [x for x in cells if x.get_text(strip=True)]
            if filled and sum(bool(NUM.match(x.get_text(strip=True))) for x in filled) >= 0.7 * len(filled):
                for r in rows:
                    cs = r.find_all(["td", "th"])
                    if len(cs) > c:
                        cs[c]["class"] = cs[c].get("class", []) + ["num"]
    for para in soup.find_all("p"):
        kids = [k for k in para.children if getattr(k, "name", None) or str(k).strip()]
        if len(kids) == 1 and getattr(kids[0], "name", None) == "em":
            para["class"] = "caption"
    for para in soup.find_all("p"):  # keep a figure and its caption on one page
        nxt = para.find_next_sibling()
        if para.find("img") and nxt is not None and "caption" in (nxt.get("class") or []):
            box = soup.new_tag("div", attrs={"class": "fig"})
            para.insert_before(box)
            box.append(para.extract())
            box.append(nxt.extract())
    return str(soup)


def stamp_footers(pdf: Path) -> None:
    """Footer text and page number on every page except the cover."""
    doc = pymupdf.open(pdf)
    ink, teal = (0.58, 0.63, 0.71), (0.055, 0.478, 0.388)
    for i, page in enumerate(doc):
        if i == 0:
            continue
        w, h = page.rect.width, page.rect.height
        page.insert_text((48, h - 30), "ContextGuard · Milestone 5 report", fontsize=7.4, fontname="helv", color=ink)
        label = str(i + 1)
        page.insert_text((w - 48 - pymupdf.get_text_length(label, "hebo", 8.4), h - 30), label, fontsize=8.4, fontname="hebo", color=teal)
    doc.set_metadata({**doc.metadata, "title": "ContextGuard Milestone 5 report"})
    tmp = pdf.with_suffix(".tmp.pdf")
    doc.save(tmp, garbage=3, deflate=True)
    doc.close()
    tmp.replace(pdf)


def find_chrome(given):
    if given:
        return given
    for cand in (os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                 shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")):
        if cand and Path(cand).exists():
            return cand
    sys.exit("Chrome or Chromium not found; pass --chrome <path>")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=None)
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out) if args.out else src.with_suffix(".pdf")
    text = src.read_text(encoding="utf-8")
    if text.lstrip().startswith("# ") and "\n---" in text:
        text = text.split("\n---", 1)[1]  # the cover replaces the title block
    body = style_html(markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"]))
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>ContextGuard Milestone 5 report</title>"
            f"<style>{CSS}</style></head><body>{COVER}{body}</body></html>")

    with tempfile.TemporaryDirectory() as tmp:
        page = Path(src.parent) / f".{src.stem}_build.html"  # next to the source so relative image paths work
        page.write_text(html, encoding="utf-8")
        try:
            subprocess.run([find_chrome(args.chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            "--virtual-time-budget=15000", f"--user-data-dir={tmp}", f"--print-to-pdf={out}", page.as_uri()],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=240)
        finally:
            page.unlink(missing_ok=True)
    stamp_footers(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
