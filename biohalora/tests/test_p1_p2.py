"""Focused P1/P2 tests: corpus dedup, grounding, provider/validation, resumable teacher generation, export."""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biohalora.distillation import generate as dist_generate
from biohalora.distillation.prepare import prepare as export_teacher
from biohalora.distillation.validate import validate_response
from biohalora.evidence import corpus as corpus_mod
from biohalora.evidence.grounding import evidence_id, ground


class CorpusTests(unittest.TestCase):
    def test_dedup_by_content_hash_and_excerpt_integrity(self):
        with TemporaryDirectory() as temp:
            store = corpus_mod.Corpus(Path(temp) / "c.jsonl")
            record = corpus_mod.make_record("https://x.org/a", "Enzymes lower activation energy.",
                                            "2026-12-03T00:00:00Z", {"license": "CC-BY"})
            store.add(record)
            store.add(dict(record))  # duplicate content hash collapses
            self.assertEqual(len(store), 1)
            self.assertEqual(store.records()[0]["license"], {"license": "CC-BY"})
            tampered = dict(record)
            tampered["excerpts"] = [{"text": "changed", "sha256": record["excerpts"][0]["sha256"]}]
            with self.assertRaises(ValueError):
                corpus_mod.validate(tampered)


class GroundingTests(unittest.TestCase):
    def test_grounds_assumption_to_matching_evidence_without_touching_answer(self):
        record = corpus_mod.make_record("https://x.org/enzyme",
                                        "Enzyme kinetics involve substrate concentration and Michaelis constants.",
                                        "2026-12-03T00:00:00Z", {"license": "CC-BY"})
        index = {evidence_id(record): record}
        example = {"id": "q", "assumptions": ["enzyme kinetics with substrate concentration"],
                   "expected": {"value": 1.0, "unit": "uM/s"}}
        grounded = ground(example, index)
        self.assertEqual(grounded["expected"], example["expected"])
        self.assertIn(evidence_id(record), grounded["grounding"][0]["evidence_ids"])

    def test_no_evidence_leaves_empty_ids(self):
        example = {"id": "q", "assumptions": ["completely unrelated xyzzy"]}
        self.assertEqual(ground(example, {})["grounding"][0]["evidence_ids"], [])


class ValidationTests(unittest.TestCase):
    def _ex(self):
        return {"id": "a", "domain": "acid_base", "answer_kind": "numeric",
                "expected": {"value": 1.0, "unit": "M"}, "rtol": 1e-6, "atol": 1e-9}

    def test_accepts_correct_and_rejects_wrong_and_malformed(self):
        self.assertTrue(validate_response(self._ex(), json.dumps({"value": 1000.0, "unit": "mM"}))["accepted"])
        self.assertEqual(validate_response(self._ex(), json.dumps({"value": 2.0, "unit": "M"}))["reason"],
                         "value_mismatch")
        self.assertEqual(validate_response(self._ex(), "not json")["reason"], "malformed_json")
        self.assertEqual(validate_response(self._ex(), json.dumps({"value": 1.0, "unit": "kg"}))["reason"],
                         "unknown_unit")


class GenerationTests(unittest.TestCase):
    def test_resumable_generation_skips_done_and_records_provenance(self):
        examples = ([{"id": f"q{i}", "prompt": "p", "domain": "acid_base", "answer_kind": "numeric",
                      "expected": {"value": 1.0, "unit": "M"}, "rtol": 1e-6, "atol": 1e-9}
                     for i in range(3)]
                    + [{"id": "a", "prompt": "p", "domain": "acid_base", "answer_kind": "numeric",
                        "expected": {"value": 1.0, "unit": "M"}, "rtol": 1e-6, "atol": 1e-9}])
        with TemporaryDirectory() as temp:
            out = Path(temp) / "gen.jsonl"
            out.write_text(json.dumps({"id": "q0", "prompt": "p", "response": "x",
                                       "teacher": {}, "verdict": {"accepted": False}}) + "\n")
            calls = []

            def fake_chat(config, model, messages, temperature, max_tokens, timeout):
                calls.append(messages)
                return json.dumps({"value": 1.0, "unit": "M"})

            with patch.object(dist_generate.providers, "provider_config",
                              return_value={"provider": "baseten", "api_key": "k", "base_url": "https://x"}), \
                    patch.object(dist_generate.providers, "chat", side_effect=fake_chat):
                result = asyncio.run(dist_generate.generate_many(examples, "baseten", "teacher-model", out))
            self.assertEqual(result["skipped"], 1)
            self.assertEqual(result["generated"], 3)
            rows = [json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[1]["teacher"]["provider"], "baseten")


class ExportTests(unittest.TestCase):
    def test_exports_only_accepted_to_halo_messages_and_refuses_frozen_names(self):
        with TemporaryDirectory() as temp:
            gen = Path(temp) / "gen.jsonl"
            rows = [
                {"id": "a", "prompt": "p1", "response": "{}", "teacher": {}, "verdict": {"accepted": True}},
                {"id": "b", "prompt": "p2", "response": "{}", "teacher": {}, "verdict": {"accepted": False}},
            ]
            gen.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = Path(temp) / "teacher_sft.jsonl"
            result = export_teacher(gen, out)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["rejected"], 1)
            exported = [json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual(exported[0]["messages"][0]["role"], "user")
            with self.assertRaises(ValueError):
                export_teacher(gen, Path(temp) / "train_sft.jsonl")


if __name__ == "__main__":
    unittest.main()
