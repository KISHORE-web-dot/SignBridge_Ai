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

export function escapeCsvCell(value: string | number): string {
  const str = String(value);
  if (str.includes(',') || str.includes('"') || str.includes('\n')) {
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
