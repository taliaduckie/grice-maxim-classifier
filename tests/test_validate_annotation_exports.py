"""Annotation intake must not silently accept malformed or incomplete exports."""
import csv
import sys

import pytest

from src import validate_annotation_exports as validator


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow((*validator.BASE, *validator.LABELS))
        w.writerows(rows)


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "source.csv"
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    a = ("0123456789ab", "Question?", "Answer.", "Cooperative", "none", "5", "")
    b = ("abcdef012345", "Other question?", "Reply.", "unlabelable", "", "1", "Missing referent.")
    rows = [a, b]
    write(source, rows)
    write(first, rows)
    write(second, rows[::-1])
    return source, first, second, rows


def test_valid_exports_can_have_different_row_order(inputs, monkeypatch, capsys):
    source, first, second, _ = inputs
    monkeypatch.setattr(sys, "argv", ["validate", *(str(p) for p in (source, first, second))])
    validator.main()
    output = capsys.readouterr().out
    assert output.count("2 structurally valid judgments") == 2
    assert "does not establish human authorship or independence" in output


def test_duplicate_ids_are_rejected(inputs):
    source, _, second, rows = inputs
    write(second, [rows[0]] * 2)
    with pytest.raises(ValueError, match="invalid or duplicate row_id"):
        validator.verify(validator.read_index(source, validator.BASE), second)


def test_changed_item_text_is_rejected(inputs):
    source, _, second, (a, b) = inputs
    write(second, [(*a[:2], "Different answer.", *a[3:]), b])
    with pytest.raises(ValueError, match="changed item text"):
        validator.verify(validator.read_index(source, validator.BASE), second)


def test_missing_rationale_is_rejected(inputs):
    source, _, second, (a, b) = inputs
    write(second, [a, (*b[:-1], "")])
    with pytest.raises(ValueError, match="missing required rationale"):
        validator.verify(validator.read_index(source, validator.BASE), second)


def test_duplicate_export_is_rejected(inputs, monkeypatch, capsys):
    source, first, second, _ = inputs
    second.write_bytes(first.read_bytes())
    monkeypatch.setattr(sys, "argv", ["validate", *(str(p) for p in (source, first, second))])
    with pytest.raises(SystemExit) as error:
        validator.main()
    assert error.value.code == 1
    assert "two distinct annotator exports" in capsys.readouterr().err
