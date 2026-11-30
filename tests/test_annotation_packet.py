import csv
import json
import re

import pytest

from build_annotator import build_packet


def get_payload(html):
    return json.loads(re.search(r"const DATA = (.*);", html).group(1))


def test_blinded_and_reproducible(tmp_path):
    sheet = tmp_path / "candidates.csv"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "context", "utterance", "source", "seen_in_training", "maxim"])
        for i in range(20):
            writer.writerow([f"{i:012x}", '</ScRiPt>\n"東京"', "=example",
                             "training metadata", "yes", "Cooperative"])
    html = build_packet(sheet, "reviewer-a")
    assert html == build_packet(sheet, "reviewer-a")
    a = get_payload(html)
    b = get_payload(build_packet(sheet, "reviewer-b"))
    assert a["rows"] != b["rows"]
    assert sorted(a["rows"], key=lambda r: r["row_id"]) == sorted(b["rows"], key=lambda r: r["row_id"])
    assert a["packet"] == b["packet"]
    assert a["reviewer"] != b["reviewer"]
    assert set(a["rows"][0]) == {"row_id", "context", "utterance"}
    assert a["rows"][0]["context"] == '</ScRiPt>\n"東京"'
    assert "</ScRiPt>" not in html
    assert "training metadata" not in html
    assert "unlabelable" in a["maxims"]
    assert {"clash", "failed_flout"} <= set(a["vtypes"])


def test_duplicate_ids_rejected(tmp_path):
    sheet = tmp_path / "candidates.csv"
    sheet.write_text("row_id,context,utterance\n1,a,b\n1,c,d\n")
    with pytest.raises(ValueError, match="duplicate"):
        build_packet(sheet, "reviewer-a")
