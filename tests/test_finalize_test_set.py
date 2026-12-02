"""Folding annotations into a frozen test set.

Run against fake annotator files so nothing depends on the real ones existing.
"""

import csv
import sys

import pytest

from src import finalize_test_set as F


def write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


ANN_COLS = ["row_id", "context", "utterance", "maxim", "violation_type",
            "confidence_1_to_5", "notes"]


def annotator(tmp_path, name, labels):
    """labels: {row_id: (maxim, vtype)}; blank vtype allowed."""
    rows = [{"row_id": rid, "context": "q?", "utterance": f"a-{rid}",
             "maxim": m, "violation_type": v, "confidence_1_to_5": "4", "notes": ""}
            for rid, (m, v) in labels.items()]
    p = tmp_path / "annotations" / f"{name}.csv"
    write(p, rows, ANN_COLS)
    return p


# --- resolution -------------------------------------------------------------

def test_unanimous_label_is_used():
    votes = [("a", "Manner", "flouting"), ("b", "Manner", "flouting")]
    assert F.resolve("x", votes, {}, 1) == ("Manner", "flouting", "unanimous", 2)


def test_disagreement_is_unresolved():
    votes = [("a", "Manner", "flouting"), ("b", "Quality", "flouting")]
    assert F.resolve("x", votes, {}, 1) is None


def test_adjudication_overrides_a_disagreement():
    votes = [("a", "Manner", "flouting"), ("b", "Quality", "flouting")]
    adj = {"x": ("Quality", "violating")}
    assert F.resolve("x", votes, adj, 1) == ("Quality", "violating", "adjudicated", 2)


def test_single_annotator_is_flagged_not_hidden():
    votes = [("a", "Cooperative", "none")]
    assert F.resolve("x", votes, {}, 1) == ("Cooperative", "none", "single-annotator", 1)


def test_min_annotators_leaves_single_votes_unresolved():
    votes = [("a", "Cooperative", "none")]
    assert F.resolve("x", votes, {}, 2) is None


def test_violation_type_tie_falls_back_to_unknown():
    """Both agree on the maxim, split on intent — the maxim survives."""
    votes = [("a", "Relation", "flouting"), ("b", "Relation", "violating")]
    maxim, vtype, *_ = F.resolve("x", votes, {}, 1)
    assert maxim == "Relation" and vtype == "unknown"


def test_violation_type_majority_wins_with_three():
    votes = [("a", "Quality", "flouting"), ("b", "Quality", "flouting"),
             ("c", "Quality", "violating")]
    assert F.resolve("x", votes, {}, 1)[1] == "flouting"


# --- schema validation -----------------------------------------------------

def test_cooperative_requires_none():
    assert F.validate("Cooperative", "flouting") is not None
    assert F.validate("Cooperative", "none") is None


def test_violation_requires_a_type_other_than_none():
    assert F.validate("Manner", "none") is not None
    assert F.validate("Manner", "unknown") is None


def test_out_of_schema_labels_are_rejected():
    assert F.validate("Sarcasm", "flouting") is not None


# --- annotation files ---------------------------------------------------------

def test_blank_and_placeholder_labels_are_dropped(tmp_path):
    p = annotator(tmp_path, "a", {"r1": ("Manner", "flouting"),
                                  "r2": ("", ""), "r3": ("?", "")})
    votes = F.load_annotations([p])
    assert set(votes) == {"r1"}


def test_short_violation_forms_are_normalised(tmp_path):
    p = annotator(tmp_path, "a", {"r1": ("Quality", "flout")})
    assert F.load_annotations([p])["r1"][0][2] == "flouting"


def test_adjudication_sheet_reads_only_decided_rows(tmp_path):
    p = tmp_path / "adj.csv"
    write(p, [
        {"row_id": "r1", "adjudicated_maxim": "Quality", "adjudicated_violation_type": "flout"},
        {"row_id": "r2", "adjudicated_maxim": "", "adjudicated_violation_type": ""},
    ], ["row_id", "adjudicated_maxim", "adjudicated_violation_type"])
    assert F.load_adjudications(p) == {"r1": ("Quality", "flouting")}


# --- training pull ------------------------------------------------------------

def test_training_rows_matching_test_text_are_removed(tmp_path):
    """The same comment is a context under the old pairing; it must go."""
    train = tmp_path / "train.csv"
    write(train, [
        {"utterance": "reply one", "context": "THE ANSWER", "maxim": "Manner"},
        {"utterance": "THE ANSWER", "context": "old question?", "maxim": "Quality"},
        {"utterance": "unrelated", "context": "unrelated q?", "maxim": "Cooperative"},
    ], ["utterance", "context", "maxim"])
    test_rows = [{"utterance": "the  answer"}]     # case/whitespace-insensitive
    kept, removed = F.pull_from_training(test_rows, train)
    assert removed == 2
    assert [r["utterance"] for r in kept] == ["unrelated"]


def test_overlap_report_counts_both_columns_and_leaves_files_alone(tmp_path):
    sheet = tmp_path / "sheet.csv"
    train = tmp_path / "train.csv"
    write(sheet, [{"utterance": text} for text in
                  [' "Hit one" ', "HIT ONE", "Hit two", "New", " "]], ["utterance"])
    write(train, [
        {"utterance": "hit  one", "context": "hit two"},
        {"utterance": "else", "context": "HIT TWO"},
        {"utterance": "new training answer", "context": ""},
    ], ["utterance", "context"])
    before = (sheet.read_bytes(), train.read_bytes())
    report = F.overlap_report(sheet, train)
    assert report["candidate_rows"] == 5
    assert report["candidate_rows_matching"] == 3
    assert report["unique_candidate_answers"] == 3
    assert report["unique_answers_in_training_utterance"] == 1
    assert report["unique_answers_in_training_context"] == 1
    assert report["unique_answers_in_either_training_column"] == 2
    assert report["training_rows_matching"] == 2   # count dual-field hit once
    assert (sheet.read_bytes(), train.read_bytes()) == before


def test_overlap_report_rejects_missing_training_column(tmp_path):
    sheet = tmp_path / "sheet.csv"
    train = tmp_path / "train.csv"
    write(sheet, [{"utterance": "answer"}], ["utterance"])
    write(train, [{"utterance": "hit"}], ["utterance"])
    with pytest.raises(ValueError, match="missing columns: context"):
        F.overlap_report(sheet, train)


def test_v2_questions_are_checked_against_both_training_fields(tmp_path):
    sheet = tmp_path / "sheet.csv"
    train = tmp_path / "train.csv"
    write(sheet, [{"context": "Held-out question?", "utterance": "fresh reply"}],
          ["context", "utterance"])
    write(train, [
        {"context": "held-out  question?", "utterance": "another reply"},
        {"context": "other prompt", "utterance": "HELD-OUT QUESTION?"},
        {"context": "other prompt", "utterance": "unrelated"},
    ], ["context", "utterance"])
    report = F.overlap_report(sheet, train)
    assert report["training_rows_matching"] == 0
    assert report["training_rows_matching_either_candidate_field"] == 2
    assert report["candidate_pairs_with_either_text_matching"] == 1
    kept, removed = F.pull_from_training(F.read(sheet), train)
    assert removed == 2
    assert [r["utterance"] for r in kept] == ["unrelated"]


def test_adjudication_cannot_override_minimum_independent_labels():
    votes = [("a", "Cooperative", "none")]
    assert F.resolve("x", votes, {"x": ("Cooperative", "none")}, 2) is None


def test_strict_review_requires_rationale_for_every_flagged_item(tmp_path):
    rid = "000000000001"
    source = tmp_path / "candidate.csv"
    row = {"row_id": rid, "context": "q?", "utterance": f"a-{rid}"}
    write(source, [row], ["row_id", "context", "utterance"])
    a = annotator(tmp_path, "a", {rid: ("Relation", "flouting")})
    b = annotator(tmp_path, "b", {rid: ("Relation", "unknown")})
    adj = tmp_path / "adjudication.csv"
    with pytest.raises(ValueError, match="no decision sheet"):
        F.verify_review_inputs(source, [a, b], adj)
    fields = [*row, "adjudicated_maxim", "adjudicated_violation_type",
              "adjudication_reason"]
    verdict = dict(row, adjudicated_maxim="unlabelable",
                   adjudicated_violation_type="", adjudication_reason="")
    write(adj, [verdict], fields)
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        F.verify_review_inputs(source, [a, b], adj)
    verdict["adjudication_reason"] = "Prior turn does not establish the referent."
    write(adj, [verdict], fields)
    assert F.verify_review_inputs(source, [a, b], adj) == {rid: ("unlabelable", "")}
    with pytest.raises(ValueError, match="distinct"):
        F.verify_review_inputs(source, [a, a], adj)


@pytest.fixture
def freeze_cli(tmp_path, monkeypatch):
    rid = "000000000001"
    source = tmp_path / "candidate.csv"
    row = {"row_id": rid, "context": "q?", "utterance": f"a-{rid}"}
    write(source, [row], list(row))
    a = annotator(tmp_path, "a", {rid: ("Relation", "flouting")})
    b = annotator(tmp_path, "b", {rid: ("Relation", "flouting")})
    records = F.read(b)
    records[0]["notes"] = "Independent second judgment."
    write(b, records, ANN_COLS)
    train = tmp_path / "train.csv"
    write(train, [
        dict(row, maxim="Relation"),
        dict(row_id="unrelated", context="Other question?", utterance="other answer", maxim="Quality"),
    ], [*row, "maxim"])
    out = tmp_path / "evaluation.csv"
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"splits": {}}\n')
    monkeypatch.setattr(F, "QA_PAIRS_PATH", source)
    monkeypatch.setattr(F, "ADJUDICATION_PATH", tmp_path / "adjudication.csv")
    monkeypatch.setattr(F, "TRAIN_PATH", train)
    monkeypatch.setattr(F, "OUT_PATH", out)
    monkeypatch.setattr(F, "MANIFEST_PATH", manifest)
    # Both files are present where the old code would have auto-discovered them.
    monkeypatch.setattr(F, "ANNOTATIONS_DIR", a.parent, raising=False)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["finalize_test_set.py", *map(str, args)])
        return F.main()

    return run, a, b, train, out, manifest


def test_default_cli_does_not_discover_or_write_unselected_exports(freeze_cli, capsys):
    run, _, _, train, out, manifest = freeze_cli
    originals = train.read_bytes(), manifest.read_bytes()
    assert run() == 1
    assert "Pass both human reviewer CSVs explicitly" in capsys.readouterr().err
    assert (train.read_bytes(), manifest.read_bytes()) == originals
    assert not out.exists()


def test_default_cli_rejects_marked_model_even_when_explicitly_selected(freeze_cli, capsys):
    run, a, b, train, out, manifest = freeze_cli
    records = F.read(b)
    records[0]["notes"] = "[model annotation] Agreements do not make this a human review."
    write(b, records, ANN_COLS)
    originals = train.read_bytes(), manifest.read_bytes()
    assert run("--annotations", a, b) == 1
    assert "model annotation is not a human review" in capsys.readouterr().err
    assert (train.read_bytes(), manifest.read_bytes()) == originals
    assert not out.exists()


def test_default_cli_freezes_after_two_complete_explicit_exports(freeze_cli):
    run, a, b, train, out, manifest = freeze_cli
    assert run("--annotations", a, b) == 0
    assert F.read(out)[0]["n_annotators"] == "2"
    assert [r["row_id"] for r in F.read(train)] == ["unrelated"]
    assert '"test_natural_v2"' in manifest.read_text()
