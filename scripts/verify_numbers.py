"""
Check that the numbers quoted in README.md and docs/ match the result CSVs. Read-only: nothing is modified.

1. README results table (between the RESULTS_TABLE markers): every number is compared with
   results/summary_table.csv AND with a fresh recomputation from the raw condition files (seeds 0-2).
2. Tagged numbers. A number that comes from a CSV is written with an invisible tag right after it, for example
   0.4968<!--v:acc:C_source:32-->. The script recomputes the value named by the tag from the raw CSVs, rounds
   to the number of decimals written, and prints PASS or FAIL. Tag keys (arguments after the colons):
     acc/std/kappa:COND[:K]   mean / std (ddof=1) across subjects of the seed-averaged value
     subj:COND:SUBJECT[:K]    one subject's seed-averaged accuracy
     diff:A:B[:K]  p:A:B[:K]  npos:A:B[:K]  nneg:A:B[:K]   paired difference, two-sided Wilcoxon p, subjects with A>B / A<B
     bonf:A:B:K:M             p multiplied by M (Bonferroni), capped at 1
     minp:N                   smallest two-sided exact Wilcoxon p with N pairs (2 / 2^N)
     ntrail:A:B:SEEDS         subjects whose mean of A (seeds as digits, e.g. 012) is below that of B
     sdiff:A:B:SUBJECT[:K]    one subject's paired difference, A minus B (seed-averaged)
     sstd:COND:SUBJECT[:K]    one subject's standard deviation across seeds (ddof=1)
     ln:N                     natural logarithm of N (cross-entropy loss of a uniform guess over N classes)
     accall:FILE:SEEDS        mean over subjects of the seed-averaged accuracy in results/FILE.csv
     rows:FILE[:COND]         row count of results/FILE.csv   bge/ble:FILE:N[:SEEDS]  best_epoch >= / <= N
     eshare:B|C  ediff  ep    explain_summary.csv: sensorimotor share, C minus B, Wilcoxon p
     edrop:B|C:top|rand  elarger:B|C  eneg:B|C:SUBJECT  eimp:B|C:CHANNEL   explain_sanity / channel importance
     bn_new  bn_old           BatchNorm momentum default in src/models.py / in the installed braindecode source
   COND is A, B, C_source, C_target, C_frozen_source, C_frozen_target, D, D_long or csp (CSP+LDA).
3. Hand-typed numbers that look like results (decimals with 2 or more digits, percentages, p = ...) and carry no tag
   are listed as UNCHECKED. Integers and configuration values are not listed.
4. Unfinished items: TODO/FIXME/placeholder text, an empty README table, requirements pins that do not match the
   installed packages, stray files.
Exit code 1 if any number fails (with --strict also if anything is unchecked or unfinished).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import re
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_readme_table as mrt  # noqa: E402

K_FREE = ('A', 'B', 'csp')
REQUIRED_PACKAGES = ['braindecode', 'moabb', 'mne', 'torch', 'numpy', 'pandas', 'scikit-learn', 'scipy',
                     'matplotlib', 'pytest']
DOC_FILES = ['README.md', 'docs/limitations.md', 'docs/viva_notes.md', 'docs/method_summary.md',
             'docs/future_scope.md']
TAG = re.compile(r'(-?\d+(?:\.\d+)?)\s*<!--v:([^>]*?)-->')
HTML_COMMENT = re.compile(r'<!--.*?-->')
CODE_SPAN = re.compile(r'`[^`]*`')
URL = re.compile(r'https?://\S+')
RESULT_LIKE = re.compile(r'(?<![\w.])\d+\.\d{2,}|(?<![\w.])\d+(?:\.\d+)?\s*%|\bp\s*[=<>]\s*[0-9.]+')
TODO_PATTERN = re.compile(r'\b(TODO|FIXME|XXX|TBD|WIP)\b|[Pp]laceholder|Will be implemented|NotImplementedError')


def rel(path: Path) -> str:
    """Path relative to the project root, for printing."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


class Data:
    """Recomputes every quoted number from the raw result CSVs (never from the derived tables)."""

    def __init__(self, results_dir: Path, seeds: list[int]):
        self.dir, self.seeds, self._cache = results_dir, seeds, {}

    def csv(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            path = self.dir / f"{name}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            self._cache[name] = pd.read_csv(path)
        return self._cache[name]

    def runs(self, cond: str) -> pd.DataFrame:
        """Raw rows of one condition (all seeds)."""
        if cond in ('A', 'B'):
            df = self.csv('condition_' + cond)
            return df[df['condition'] == cond]
        if cond in ('D', 'D_long'):
            df = self.csv('condition_D')
            return df[df['condition'] == cond]
        if cond.startswith('C_frozen_'):
            df = self.csv('condition_C')
            return df[(df['condition'] == 'C_frozen') & (df['norm'] == cond[len('C_frozen_'):])]
        if cond.startswith('C_'):
            df = self.csv('condition_C')
            return df[(df['condition'] == 'C') & (df['norm'] == cond[2:])]
        raise KeyError(f"unknown condition '{cond}'")

    @staticmethod
    def _k(k):
        return None if k in (None, '', '-') else int(k)

    def sm(self, cond: str, k=None, seeds=None, metric: str = 'accuracy') -> pd.Series:
        """Per-subject value, averaged over seeds (and restricted to k for C, D and D_long)."""
        if cond == 'csp':
            return self.csv('baseline_csp_lda').set_index('subject')[metric]
        df = self.runs(cond)
        df = df[df['seed'].isin(self.seeds if seeds is None else seeds)]
        if cond not in ('A', 'B'):
            if k is None:
                raise ValueError(f"{cond} needs a k")
            df = df[df['k'] == int(k)]
        return df.groupby('subject')[metric].mean()

    def pair(self, a: str, b: str, k=None) -> tuple[pd.Series, pd.Series]:
        x, y = self.sm(a, k), self.sm(b, k)
        idx = x.index.intersection(y.index)
        return x.loc[idx], y.loc[idx]

    @staticmethod
    def _seeds(s: str) -> list[int]:
        return [int(c) for c in s]

    # ---- tag keys: value(key) calls k_<name>(*arguments) ----
    def value(self, key: str) -> float:
        name, *args = [t.strip() for t in key.split(':')]
        fn = getattr(self, 'k_' + name, None)
        if fn is None:
            raise KeyError(f"unknown tag key '{name}'")
        return float(fn(*args))

    def k_acc(self, cond, k=None): return self.sm(cond, self._k(k)).mean()
    def k_std(self, cond, k=None): return self.sm(cond, self._k(k)).std(ddof=1)
    def k_kappa(self, cond, k=None): return self.sm(cond, self._k(k), metric='kappa').mean()
    def k_subj(self, cond, subject, k=None): return self.sm(cond, self._k(k)).loc[int(subject)]

    def k_diff(self, a, b, k=None):
        x, y = self.pair(a, b, self._k(k))
        return (x - y).mean()

    def k_p(self, a, b, k=None):
        x, y = self.pair(a, b, self._k(k))
        return wilcoxon(x.to_numpy(), y.to_numpy(), alternative='two-sided').pvalue

    def k_npos(self, a, b, k=None):
        x, y = self.pair(a, b, self._k(k))
        return int((x - y > 0).sum())

    def k_nneg(self, a, b, k=None):
        x, y = self.pair(a, b, self._k(k))
        return int((x - y < 0).sum())

    def k_bonf(self, a, b, k, m): return min(1.0, self.k_p(a, b, k) * int(m))
    def k_minp(self, n): return 2.0 / 2 ** int(n)

    def k_ntrail(self, a, b, seeds):
        x = self.sm(a, None, self._seeds(seeds))
        y = self.sm(b, None, self._seeds(seeds))
        idx = x.index.intersection(y.index)
        return int((x.loc[idx] < y.loc[idx]).sum())

    def k_sdiff(self, a, b, subject, k=None):
        x, y = self.pair(a, b, self._k(k))
        return (x - y).loc[int(subject)]

    def k_sstd(self, cond, subject, k=None):
        df = self.runs(cond)
        df = df[df['seed'].isin(self.seeds) & (df['subject'] == int(subject))]
        if cond not in ('A', 'B'):
            df = df[df['k'] == self._k(k)]
        return df['accuracy'].std(ddof=1)

    def k_ln(self, n): return math.log(float(n))

    def k_accall(self, name, seeds):
        df = self.csv(name)
        df = df[df['seed'].isin(self._seeds(seeds))]
        return df.groupby('subject')['accuracy'].mean().mean()

    def k_rows(self, name, cond=None):
        df = self.csv(name)
        return len(df if not cond else df[df['condition'] == cond])

    def k_bge(self, name, n, seeds=None):
        df = self.csv(name)
        df = df[df['seed'].isin(self.seeds if seeds is None else self._seeds(seeds))]
        return int((df['best_epoch'] >= int(n)).sum())

    def k_ble(self, name, n, seeds=None):
        df = self.csv(name)
        df = df[df['seed'].isin(self.seeds if seeds is None else self._seeds(seeds))]
        return int((df['best_epoch'] <= int(n)).sum())

    def _esummary(self, row_type):
        df = self.csv('explain_summary')
        return df[df['row_type'] == row_type].iloc[0]

    def k_eshare(self, cond): return self._esummary('mean')['share_' + cond]
    def k_ediff(self): return self._esummary('mean')['diff_C_minus_B']
    def k_ep(self): return self._esummary('wilcoxon')['p_value']

    def _esanity(self, cond):
        s = self.csv('explain_sanity')
        return s[s['condition'] == cond]

    def k_edrop(self, cond, which):
        s = self._esanity(cond)
        return s['drop_top5' if which == 'top' else 'mean_drop_random5'].mean()

    def k_elarger(self, cond):
        s = self._esanity(cond)
        return int((s['drop_top5'] > s['mean_drop_random5']).sum())

    def k_eneg(self, cond, subject):
        s = self._esanity(cond)
        return int((s[s['subject'] == int(subject)]['drop_top5'] < 0).sum())

    def k_eimp(self, cond, channel):
        df = self.csv('explain_channel_importance')
        d = df[(df['condition'] == cond) & (df['class'] == 'all') & (df['channel'] == channel)]
        return d.groupby('subject')['importance'].mean().mean()

    def k_bn_new(self):
        m = re.search(r'bn_momentum:\s*float\s*=\s*([0-9.]+)', (ROOT / 'src' / 'models.py').read_text(encoding='utf-8'))
        return float(m.group(1))

    def k_bn_old(self):
        spec = importlib.util.find_spec('braindecode')
        src = Path(list(spec.submodule_search_locations)[0]) / 'models' / 'eegnet.py'
        m = re.search(r'batch_norm_momentum:\s*float\s*=\s*([0-9.]+)', src.read_text(encoding='utf-8'))
        return float(m.group(1))


# ----------------------------------------------------------------------------------------------
def decimals_of(text_num: str) -> int:
    """Number of digits after the decimal point in the text as written."""
    return len(text_num.split('.')[1]) if '.' in text_num else 0


def matches(written: str, expected: float) -> bool:
    """True if the number as written equals the expected value rounded to the written precision."""
    return abs(expected - float(written)) <= 0.5 * 10 ** (-decimals_of(written)) + 1e-9


def check_tags(data: Data, files: list[Path]) -> tuple[int, int]:
    """PASS/FAIL for every tagged number in the documents."""
    n_pass = n_fail = 0
    for path in files:
        if not path.exists():
            print(f"[MISSING] {rel(path)} not found")
            continue
        for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            for m in TAG.finditer(line):
                written, key = m.group(1), m.group(2).strip()
                try:
                    expected = data.value(key)
                    ok = matches(written, expected)
                    detail = f"written {written}, CSV value {expected:.6f}  [{key}]"
                except Exception as e:  # report and keep going
                    ok, detail = False, f"cannot compute [{key}]: {type(e).__name__}: {e}"
                print(f"[{'PASS' if ok else 'FAIL'}] {rel(path)}:{i}  {detail}")
                n_pass, n_fail = n_pass + ok, n_fail + (not ok)
    return n_pass, n_fail


def check_table(data: Data, readme: Path, summary_path: Path) -> tuple[int, int, int]:
    """Check the README results table against summary_table.csv and a raw recomputation. Returns (pass, fail, todo)."""
    if not readme.exists():
        print("[MISSING] README.md not found")
        return 0, 0, 1
    rows = mrt.parse_table_rows(readme.read_text(encoding='utf-8'))
    if rows is None:
        print("[TODO] README.md has no RESULTS_TABLE markers")
        return 0, 0, 1
    if not rows:
        print("[TODO] the README results table is empty: run scripts/analyze.py and scripts/make_readme_table.py")
        return 0, 0, 1
    summary = pd.read_csv(summary_path)
    n_pass = n_fail = 0
    for r in rows:
        key, k = r['key'], r['k']
        sel = summary[(summary['condition'] == mrt.CSV_NAME.get(key, key))
                      & ((summary['k'] == k) if k is not None else summary['k'].isna())]
        where = f"{r['label']}, k={'-' if k is None else k}"
        if len(sel) != 1:
            print(f"[FAIL] README table | {where} | no unique row in {summary_path.name}")
            n_fail += 1
            continue
        s = sel.iloc[0]
        raw_k = None if key in K_FREE else k
        checks = [
            ('accuracy mean', r['acc_text'], s['mean_accuracy'], data.sm(key, raw_k).mean()),
            ('accuracy std', r['std_text'], s['std_accuracy'], data.sm(key, raw_k).std(ddof=1)),
            ('kappa mean', r['kappa_text'], s['mean_kappa'], data.sm(key, raw_k, metric='kappa').mean()),
        ]
        for name, written, from_summary, from_raw in checks:
            ok = matches(written, from_summary) and matches(written, from_raw)
            print(f"[{'PASS' if ok else 'FAIL'}] README table | {where} | {name} {written} "
                  f"(summary_table.csv {from_summary:.6f}, raw recomputation {from_raw:.6f})")
            n_pass, n_fail = n_pass + ok, n_fail + (not ok)
        if k is not None:
            ok = (r['train'] == k)
            print(f"[{'PASS' if ok else 'FAIL'}] README table | {where} | training trials {r['train']} equals k")
            n_pass, n_fail = n_pass + ok, n_fail + (not ok)
    expected_rows = len(mrt.load_rows(summary_path)[0])
    if len(rows) != expected_rows:
        print(f"[FAIL] README table has {len(rows)} rows, summary_table.csv gives {expected_rows}: regenerate it")
        n_fail += 1
    return n_pass, n_fail, 0


def scan_untagged(path: Path) -> list[tuple[int, str, str]]:
    """Result-like numbers (decimals with 2+ digits, percentages, p = ...) that carry no tag."""
    out, in_fence, in_table = [], False, False
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if line.strip().startswith('```'):
            in_fence = not in_fence
            continue
        if mrt.START in line:
            in_table = True
            continue
        if mrt.END in line:
            in_table = False
            continue
        if in_fence or in_table:
            continue
        clean = TAG.sub(' ', line)
        for pat in (HTML_COMMENT, CODE_SPAN, URL):
            clean = pat.sub(' ', clean)
        for m in RESULT_LIKE.finditer(clean):
            out.append((i, m.group(0).strip(), line.strip()[:100]))
    return out


def check_requirements(path: Path) -> tuple[int, int]:
    """Exact pins for the required packages, compared with the installed versions."""
    n_pass = n_fail = 0
    if not path.exists():
        print("[FAIL] requirements.txt not found")
        return 0, 1
    pins = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        m = re.match(r'^\s*([A-Za-z0-9_.\-]+)==([^\s;#]+)', line)
        if m:
            pins[m.group(1).lower().replace('_', '-')] = m.group(2)
    for pkg in REQUIRED_PACKAGES:
        pin = pins.get(pkg)
        try:
            installed = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            installed = None
        ok = pin is not None and installed == pin
        print(f"[{'PASS' if ok else 'FAIL'}] requirements.txt | {pkg}: pinned {pin}, installed {installed}")
        n_pass, n_fail = n_pass + ok, n_fail + (not ok)
    return n_pass, n_fail


def find_todos() -> list[str]:
    """TODO-like markers and placeholder text in the project's own text files."""
    files = [ROOT / 'README.md'] + sorted((ROOT / 'docs').glob('*.md'))
    for sub in ('src', 'scripts', 'tests'):
        files += sorted((ROOT / sub).glob('*.py'))
    found = []
    for f in files:
        if f.resolve() == Path(__file__).resolve():
            continue
        for i, line in enumerate(f.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if TODO_PATTERN.search(line):
                found.append(f"{rel(f)}:{i}: {line.strip()[:100]}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description='Check numbers in README.md and docs/ against the result CSVs')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--results_dir', type=str, default=str(ROOT / 'results'))
    parser.add_argument('--strict', action='store_true', help='exit 1 also for unchecked numbers and unfinished items')
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    data = Data(results_dir, args.seeds)

    print("=" * 78 + f"\n1. README results table (seeds {args.seeds})\n" + "=" * 78)
    summary_path = results_dir / 'summary_table.csv'
    if summary_path.exists():
        t_pass, t_fail, t_todo = check_table(data, ROOT / 'README.md', summary_path)
    else:
        print(f"[TODO] {summary_path} not found: run scripts/analyze.py first")
        t_pass = t_fail = 0
        t_todo = 1

    print("\n" + "=" * 78 + "\n2. Tagged numbers in README.md and docs/\n" + "=" * 78)
    files = [ROOT / f for f in DOC_FILES]
    g_pass, g_fail = check_tags(data, files)

    print("\n" + "=" * 78 + "\n3. requirements.txt pins versus installed packages\n" + "=" * 78)
    r_pass, r_fail = check_requirements(ROOT / 'requirements.txt')

    print("\n" + "=" * 78 + "\n4. Hand-typed result-like numbers WITHOUT a tag (cannot be checked)\n" + "=" * 78)
    n_unchecked = 0
    for f in files:
        if f.exists():
            for i, num, ctx in scan_untagged(f):
                print(f"[UNCHECKED] {rel(f)}:{i}: '{num}' in: {ctx}")
                n_unchecked += 1
    if not n_unchecked:
        print("none")

    print("\n" + "=" * 78 + "\n5. Unfinished items\n" + "=" * 78)
    unfinished = []
    if t_todo:
        unfinished.append("README results table is not generated")
    unfinished += [f"TODO-like text: {s}" for s in find_todos()]
    if (ROOT / '$null').exists():
        unfinished.append("stray file '$null' in the project root (probably created by a redirect)")
    for item in unfinished:
        print(f"[TODO] {item}")
    if not unfinished:
        print("none")

    print("\n" + "=" * 78)
    print(f"SUMMARY: table {t_pass} pass / {t_fail} fail; tagged numbers {g_pass} pass / {g_fail} fail; "
          f"requirements {r_pass} pass / {r_fail} fail; {n_unchecked} unchecked; {len(unfinished)} unfinished")
    failed = t_fail + g_fail + r_fail
    print("RESULT: " + ("FAIL (see [FAIL] lines above)" if failed else "all checked numbers PASS"))
    sys.exit(1 if failed or (args.strict and (n_unchecked or unfinished)) else 0)


if __name__ == '__main__':
    main()