"""BioHaloRa review sampling, scientific context and frozen-source protection."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from biohalora.compare import read_jsonl
from biohalora.review import REVIEW_FIELDS, SOURCES, build_packet, select_sample, write_packet


DATA = Path(__file__).resolve().parents[1] / "data"


class ReviewTests(unittest.TestCase):
    def test_strata_are_covered_and_selection_ignores_row_order(self):
        splits = {split: read_jsonl(DATA / name) for split, name in SOURCES.items()}
        sample = select_sample(splits)
        reversed_splits = {key: list(reversed(value)) for key, value in reversed(list(splits.items()))}
        self.assertEqual(sample, select_sample(reversed_splits))
        strata = {(split, row["domain"], row.get("difficulty", "unclassified"),
                   row.get("answer_kind", "numeric"))
                  for split, rows in splits.items() for row in rows}
        self.assertEqual({tuple(row["stratum"]) for row in sample}, strata)
        self.assertEqual(len(sample), 49)
        self.assertEqual(len({row["example"]["id"] for row in sample}), len(sample))

    def test_packet_is_reproducible_and_preserves_complete_scientific_context(self):
        before = {name: (DATA / name).read_bytes() for name in SOURCES.values()}
        files = build_packet(DATA)
        self.assertEqual(files, build_packet(DATA))
        source_rows = {row["id"]: row for name in SOURCES.values() for row in read_jsonl(DATA / name)}
        rows = [json.loads(line) for line in files["sample.jsonl"].splitlines()]
        for selected in rows:
            self.assertEqual(selected["example"], source_rows[selected["example"]["id"]])
            self.assertEqual(selected["human_review"], dict.fromkeys(REVIEW_FIELDS, ""))
        csv_rows = list(csv.DictReader(io.StringIO(files["sample.csv"].decode())))
        self.assertEqual(len(csv_rows), len(rows))
        for csv_row, row in zip(csv_rows, rows, strict=True):
            self.assertEqual(csv_row["prompt"], row["example"]["prompt"])
            self.assertEqual(json.loads(csv_row["expected"]), row["example"]["expected"])
        self.assertEqual(before, {name: (DATA / name).read_bytes() for name in SOURCES.values()})
        self.assertEqual(json.loads(files["manifest.json"])["review_status"], "unreviewed")

    def test_existing_human_edits_are_preserved_and_collision_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            write_packet(target)
            write_packet(target)
            edited = b"Human review notes must survive\n"
            (target / "sample.csv").write_bytes(edited)
            with self.assertRaisesRegex(ValueError, "differs"):
                write_packet(target)
            self.assertEqual((target / "sample.csv").read_bytes(), edited)
        for path in (DATA, DATA / "phase2b"):
            with self.assertRaisesRegex(ValueError, "outside"):
                write_packet(path)

    def test_source_duplicates_and_empty_splits_fail(self):
        row = {"id": "same", "domain": "test"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select_sample({"a": [row], "b": [row]})
        with self.assertRaisesRegex(ValueError, "empty"):
            select_sample({"a": []})


if __name__ == "__main__":
    unittest.main()
