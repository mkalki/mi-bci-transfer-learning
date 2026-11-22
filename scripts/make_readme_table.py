"""
Fill the results table of README.md from results/summary_table.csv. No number is typed by hand.

results/summary_table.csv is written by scripts/analyze.py from the raw result files (seeds 0-2): accuracy is
first averaged over seeds within each subject, then the mean and the standard deviation are taken across the
9 subjects. This script only formats that CSV. The table sits between two marker comments in README.md and only
the text between the markers is replaced. scripts/verify_numbers.py checks the finished table again, both against
summary_table.csv and against a fresh recomputation from the raw condition files.

Run:  .\venv\Scripts\python.exe scripts\make_readme_table.py          (use --print_only to just print the table)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- RESULTS_TABLE_START -->"
END = "<!-- RESULTS_TABLE_END -->"

# key used in this project's tools -> label shown in the README table
LABEL = {
    'A': 'A: within-subject',
    'B': 'B: zero-shot leave-one-subject-out',
    'C_source': 'C: pretrain + fine-tune (source norm)',
    'C_target': 'C: pretrain + fine-tune (target norm)',
    'C_frozen_source': 'C_frozen: temporal block frozen (source norm)',
    'C_frozen_target': 'C_frozen: temporal block frozen (target norm)',
    'D': 'D: from scratch, 30 epochs',
    'D_long': 'D_long: from scratch, longer',
    'csp': 'CSP+LDA reference',
}
# key -> name of the condition column in summary_table.csv
CSV_NAME = {'csp': 'CSP+LDA (reference)'}
ORDER = list(LABEL)


def load_rows(summary_path: Path) -> tuple[list[dict], list[str]]:
    """Table rows (one per condition and k) read from summary_table.csv, plus the keys that were not found."""
    df = pd.read_csv(summary_path)
    rows, missing = [], []
    for key in ORDER:
        sub = df[df['condition'] == CSV_NAME.get(key, key)].sort_values('k', na_position='first')
        if sub.empty:
            missing.append(key)
            continue
        for r in sub.itertuples():
            rows.append({'key': key, 'label': LABEL[key],
                         'k': None if pd.isna(r.k) else int(round(r.k)),
                         'train': None if pd.isna(r.train_trials) else int(round(r.train_trials)),
                         'acc': float(r.mean_accuracy), 'std': float(r.std_accuracy),
                         'kappa': float(r.mean_kappa)})
    return rows, missing


def render_table(rows: list[dict]) -> str:
    """Markdown table; accuracy and kappa have 4 decimals, k and training trials are integers."""
    head = ("| Condition | k (fine-tuning trials) | Training trials | Test accuracy, mean ± std across subjects "
            "| Cohen's kappa (mean) |\n|---|---:|---:|---|---:|")
    lines = [head]
    for r in rows:
        k = '-' if r['k'] is None else str(r['k'])
        train = '-' if r['train'] is None else str(r['train'])
        lines.append(f"| {r['label']} | {k} | {train} | {r['acc']:.4f} ± {r['std']:.4f} | {r['kappa']:.4f} |")
    return "\n".join(lines)


def extract_table(text: str) -> str | None:
    """Text between the two marker comments, or None if a marker is missing."""
    s, e = text.find(START), text.find(END)
    if s < 0 or e < s:
        return None
    return text[s + len(START):e]


def parse_table_rows(text: str) -> list[dict] | None:
    """Parse the table in README text back into rows (None if the markers are missing, [] if it is empty)."""
    body = extract_table(text)
    if body is None:
        return None
    rev = {v: k for k, v in LABEL.items()}
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith('|') or set(line.replace('|', '').strip()) <= set('-: '):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        if len(cells) < 5 or cells[0] not in rev:
            continue                                   # the header row and anything unknown is skipped
        m = re.match(r'^(-?\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)$', cells[3])
        if not m:
            continue
        rows.append({'key': rev[cells[0]], 'label': cells[0],
                     'k': None if cells[1] == '-' else int(cells[1]),
                     'train': None if cells[2] == '-' else int(cells[2]),
                     'acc_text': m.group(1), 'std_text': m.group(2), 'kappa_text': cells[4],
                     'acc': float(m.group(1)), 'std': float(m.group(2)), 'kappa': float(cells[4])})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description='Fill the README results table from results/summary_table.csv')
    parser.add_argument('--readme', type=str, default=str(ROOT / 'README.md'))
    parser.add_argument('--summary', type=str, default=str(ROOT / 'results' / 'summary_table.csv'))
    parser.add_argument('--print_only', action='store_true', help='print the table, do not touch README.md')
    args = parser.parse_args()

    summary = Path(args.summary)
    if not summary.exists():
        sys.exit(f"{summary} not found. Run scripts/analyze.py first. Nothing was changed.")
    rows, missing = load_rows(summary)
    if missing:
        print(f"WARNING: no rows for {missing} in {summary.name}; they are left out of the table.")
    if not rows:
        sys.exit("No rows to write. Nothing was changed.")
    table = render_table(rows)
    print(table)
    if args.print_only:
        return

    readme = Path(args.readme)
    text = readme.read_text(encoding='utf-8')
    s, e = text.find(START), text.find(END)
    if s < 0 or e < s:
        sys.exit(f"Markers {START} ... {END} not found in {readme}. Nothing was changed.")
    new = text[:s + len(START)] + "\n" + table + "\n" + text[e:]
    readme.write_text(new, encoding='utf-8')
    print(f"\nUpdated the results table in {readme} ({len(rows)} rows) from {summary}.")


if __name__ == '__main__':
    main()