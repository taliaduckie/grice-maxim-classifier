"""Validate independent annotation exports before measuring agreement."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from annotate import MAXIM_CHOICES, VTYPE_CHOICES

SCHEMA = set(MAXIM_CHOICES)
VTYPES = set(VTYPE_CHOICES)
BASE = ("row_id", "context", "utterance")
MODEL_NOTES_PREFIX = "[model annotation] "
LABELS = ("maxim", "violation_type", "confidence_1_to_5", "notes")


def read_index(path, fields):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}")
        rows = {}
        for line, row in enumerate(reader, 2):
            rid = row.get("row_id") or ""
            if None in row or any(row.get(k) is None for k in fields):
                raise ValueError(f"{path.name}: malformed CSV near row {line}")
            if not re.fullmatch(r"[0-9a-f]{12}", rid) or rid in rows:
                raise ValueError(f"{path.name}: invalid or duplicate row_id near row {line}")
            rows[rid] = row
    if not rows:
        raise ValueError(f"{path.name}: no rows")
    return rows


def verify(source, sheet):
    rows = read_index(sheet, (*BASE, *LABELS))
    if rows.keys() != source.keys():
        raise ValueError(f"{sheet.name}: missing {len(source.keys() - rows.keys())} IDs; "
                         f"unexpected {len(rows.keys() - source.keys())} IDs")
    counts = Counter()
    for rid, row in rows.items():
        if any(row[k] != source[rid][k] for k in BASE[1:]):
            raise ValueError(f"{sheet.name}: changed item text for {rid}")
        m, v, c, n = (row[k].strip() for k in LABELS)
        if row["notes"].lstrip().startswith(MODEL_NOTES_PREFIX.rstrip()):
            raise ValueError(f"{sheet.name}: model annotation is not a human review for {rid}")
        if m == "Cooperative":
            valid_v = v == "none"
        elif m == "unlabelable":
            valid_v = not v
        else:
            valid_v = v in VTYPES
        if m not in SCHEMA or not valid_v or c not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"{sheet.name}: incomplete or invalid judgment for {rid}")
        if (c in {"1", "2", "3"} or m == "unlabelable" or v == "clash") and not n:
            raise ValueError(f"{sheet.name}: missing required rationale for {rid}")
        counts[m] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("sheets", type=Path, nargs=2)
    args = ap.parse_args()
    a, b = args.sheets
    try:
        if a.stem == b.stem or a.samefile(b) or a.read_bytes() == b.read_bytes():
            raise ValueError("Expected two distinct annotator exports with different names.")
        src = read_index(args.source, BASE)
        counts = [verify(src, p) for p in (a, b)]
    except (OSError, ValueError) as e:
        ap.exit(1, f"Validation failed: {e}\n")
    for p, count in zip((a, b), counts):
        print(f"{p.name}: {sum(count.values())} structurally valid judgments; {dict(sorted(count.items()))}")
    print("Validation does not establish human authorship or independence; confirm both separately.")


if __name__ == "__main__":
    main()
