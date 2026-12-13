import fs from 'node:fs/promises';
import path from 'node:path';

export interface ParsedCsv {
  headers: string[];
  rows: string[][];
}

export function parseCsvText(raw: string): ParsedCsv {
  const lines = raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length === 0) {
    return { headers: [], rows: [] };
  }

  const parseLine = (line: string): string[] => {
    const out: string[] = [];
    let current = '';
    let inQuotes = false;

    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === ',' && !inQuotes) {
        out.push(current);
        current = '';
      } else {
        current += ch;
      }
    }
    out.push(current);
    return out;
  };

  const headers = parseLine(lines[0]);
  const rows = lines.slice(1).map(parseLine);
  return { headers, rows };
}

const NUMERIC_LITERAL_RE = /^-?\d+(\.\d+)?([eE][+-]?\d+)?$/;
const FORMULA_TRIGGER_RE = /^[=+\-@\t\r]/;

export function sanitizeCsvString(raw: string): string {
  // Strip NUL and non-printable ASCII control chars except tab/newline
  const cleaned = raw.replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '');
  if (cleaned === '') return '';
  if (NUMERIC_LITERAL_RE.test(cleaned)) {
    return cleaned;
  }
  const trimmedStart = cleaned.replace(/^[\s\u00A0]+/, '');
  if (FORMULA_TRIGGER_RE.test(cleaned) || FORMULA_TRIGGER_RE.test(trimmedStart)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function escapeCsvCell(value: string | number): string {
  const str = typeof value === 'number' ? String(value) : sanitizeCsvString(String(value));
  if (str.includes(',') || str.includes('"') || str.includes('\n') || str.includes('\r')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export async function readCsvFile(filePath: string): Promise<ParsedCsv> {
  const text = await fs.readFile(filePath, 'utf-8');
  return parseCsvText(text);
}

export async function appendCsvRow(
  filePath: string,
  headers: string[],
  rowValues: Array<string | number>
): Promise<void> {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  let exists = false;
  try {
    await fs.access(filePath);
    exists = true;
  } catch {
    exists = false;
  }

  const serialized = rowValues.map(escapeCsvCell).join(',') + '\n';
  if (!exists) {
    const headerLine = headers.map(escapeCsvCell).join(',') + '\n';
    await fs.writeFile(filePath, headerLine + serialized, 'utf-8');
  } else {
    const content = await fs.readFile(filePath, 'utf-8');
    const prefix = content.length > 0 && !content.endsWith('\n') ? '\n' : '';
    await fs.appendFile(filePath, prefix + serialized, 'utf-8');
  }
}

export const REAL_FEATURE_COLUMNS: string[] = Array.from({ length: 21 }, (_, i) => [
  `x${i}`,
  `y${i}`,
  `z${i}`,
]).flat();

export const SYNTHETIC_FEATURE_COLUMNS: string[] = Array.from(
  { length: 63 },
  (_, i) => `f${String(i).padStart(2, '0')}`
);
