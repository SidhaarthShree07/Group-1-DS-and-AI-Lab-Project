/* Reads a chosen CSV in the browser before upload: checks type, size and emptiness, finds the delimiter,
   and returns a small preview. The server still does its own checks (see API.md). */

function splitLine(line, d) {
  const out = []; let cur = '', q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) { if (ch === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += ch; }
    else if (ch === '"') q = true;
    else if (ch === d) { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

/* formats the job API converts to CSV itself (app/api/convert.py); the browser cannot preview them */
const CONVERTED = /\.(xlsx|xlsm|xls|ods|json|jsonl|ndjson|parquet)$/i;
const TEXT_TABLE = /\.(csv|tsv|txt)$/i;

export async function readCsv(file, maxMB) {
  const name = file.name || 'table.csv';
  if (!TEXT_TABLE.test(name) && !CONVERTED.test(name) && file.type !== 'text/csv') throw new Error(`Upload failed. ${name} is not a supported file. Use CSV, TSV, Excel, ODS, JSON, JSON Lines or Parquet.`);
  if (file.size === 0) throw new Error(`Upload failed. ${name} is empty.`);
  if (file.size > maxMB * 1024 * 1024) throw new Error(`Upload failed. ${name} is over ${maxMB} MB. Split it or remove columns you do not need.`);
  if (CONVERTED.test(name)) {
    return { name, sizeKB: Math.max(1, Math.round(file.size / 1024)), rows: 0, cols: 0, header: [], preview: [], delimiter: '', converted: true };
  }
  const text = await file.text();
  const lines = text.split(/\r?\n/).filter((l) => l.length);
  if (lines.length < 2) throw new Error(`Upload failed. ${name} has a header but no rows.`);
  const first = lines[0];
  const counts = { ',': first.split(',').length, ';': first.split(';').length, '\t': first.split('\t').length };
  const delimiter = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];
  const header = splitLine(first, delimiter);
  if (header.length < 2) throw new Error(`Upload failed. ${name} has only one column. Check the delimiter.`);
  const preview = lines.slice(1, 5).map((l) => splitLine(l, delimiter));
  return {
    name, sizeKB: Math.max(1, Math.round(file.size / 1024)), rows: lines.length - 1, cols: header.length,
    header, preview, delimiter: { ',': 'comma', ';': 'semicolon', '\t': 'tab' }[delimiter]
  };
}
