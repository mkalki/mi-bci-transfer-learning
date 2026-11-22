"""Inspect BCI Competition IV-2a data for all 9 subjects, with PASS/FAIL checks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from src.data import load_subject, get_class_counts  # noqa: E402


def main():
    all_ok = True
    for sid in range(1, 10):
        print(f"\n--- Subject {sid} ---")
        try:
            d = load_subject(sid)
        except Exception as e:  # report and continue
            print(f"  ERROR loading subject {sid}: {e}")
            all_ok = False
            continue

        X, y, ses = d["X"], d["y"], d["session"]
        print(f"  Combined X shape: {X.shape}  (units: microvolts)")
        for s in ("T", "E"):
            m = ses == s
            counts = get_class_counts(y[m])
            ok = (m.sum() == 288 and counts == {0: 72, 1: 72, 2: 72, 3: 72}
                  and X.shape[1] == 22)
            all_ok &= ok
            print(f"  Session {s}: {int(m.sum())} trials, classes {counts}  "
                  f"{'PASS' if ok else 'FAIL'}")
            print(f"    min {X[m].min():.2f}  max {X[m].max():.2f}  mean {X[m].mean():.3f}")

    print("\nOVERALL:", "PASS" if all_ok else "FAIL (investigate before continuing)")


if __name__ == "__main__":
    main()