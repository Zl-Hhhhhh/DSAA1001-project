"""Check that predictions.csv is a valid submission for the hidden test set.

Usage:
    python check_predictions.py predictions.csv test_input.csv
"""
import csv
import sys


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader, [])]
        return header, [row for row in reader if any(cell.strip() for cell in row)]


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    pred_path, test_path = sys.argv[1], sys.argv[2]
    errors = []

    test_header, test_rows = read_csv(test_path)
    id_col = test_header.index("Inspection ID")
    test_ids = [row[id_col].strip() for row in test_rows]

    header, rows = read_csv(pred_path)
    if header != ["Inspection ID", "pred_fail"]:
        hint = " -- extra index column? save with to_csv(..., index=False)" if header[:1] == [""] else ""
        errors.append(f"header must be exactly: Inspection ID,pred_fail (found: {','.join(header)}){hint}")
    bad_width = [i + 2 for i, row in enumerate(rows) if len(row) != 2]
    if bad_width:
        errors.append(f"{len(bad_width)} line(s) do not have exactly 2 columns, e.g. line {bad_width[0]}")

    rows = [row for row in rows if len(row) == 2]
    ids = [row[0].strip() for row in rows]
    preds = [row[1].strip() for row in rows]

    if len(rows) != len(test_ids):
        errors.append(f"expected {len(test_ids)} rows, found {len(rows)}")
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        errors.append(f"{len(dupes)} duplicated Inspection ID(s), e.g. {dupes[:3]}")
    missing = sorted(set(test_ids) - set(ids))
    extra = sorted(set(ids) - set(test_ids))
    if missing:
        errors.append(f"{len(missing)} test ID(s) missing, e.g. {missing[:3]}")
    if extra:
        errors.append(f"{len(extra)} ID(s) not in test_input.csv, e.g. {extra[:3]}")
    bad = [(i, p) for i, p in zip(ids, preds) if p not in ("0", "1")]
    if bad:
        errors.append(f"{len(bad)} pred_fail value(s) are not the integer 0 or 1, e.g. {bad[:3]}")

    if errors:
        print("NOT VALID:")
        for e in errors:
            print("  -", e)
        return 1
    n_fail = preds.count("1")
    print(f"OK: {len(rows)} predictions, {n_fail} predicted Fail ({n_fail / len(rows):.1%}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
