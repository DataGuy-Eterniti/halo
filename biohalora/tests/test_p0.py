"""Focused P0 tests: telemetry parsing, SFT plan validation, resumable inference, few-shot, evaluation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from biohalora import telemetry
from biohalora.evaluate import evaluate
from biohalora.infer import _completed_ids, _messages, build_plan, read_exemplars
from biohalora.training import CONFIG_PHASE2B
from biohalora.training import build_plan as build_sft_plan


class TelemetryTests(unittest.TestCase):
    def _state(self, history, **extra):
        data = {"log_history": history, "global_step": 4, "metrics": {"train_samples_per_second": 2.5}}
        data.update(extra)
        return data

    def test_curve_keeps_observations_and_rejects_nonfinite_loss(self):
        with TemporaryDirectory() as temp:
            good = Path(temp) / "s.json"
            good.write_text(json.dumps(self._state([{"step": 0, "loss": 1.0}, {"step": 1, "loss": 0.5}])))
            curve = telemetry.training_curve(good)
            self.assertEqual([p["loss"] for p in curve], [1.0, 0.5])
            bad = Path(temp) / "b.json"
            bad.write_text(json.dumps(self._state([{"step": 0, "loss": float("inf")}])))
            with self.assertRaises(ValueError):
                telemetry.training_curve(bad)

    def test_summary_reports_throughput(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "s.json"
            path.write_text(json.dumps(self._state([{"step": 0, "loss": 1.0}, {"step": 4, "loss": 0.3}])))
            record = telemetry.summarize(path)
            self.assertEqual(record["loss_observations"], 2)
            self.assertEqual(record["last_loss"], 0.3)
            self.assertEqual(record["throughput"]["samples_per_second"], 2.5)

    def test_gpu_csv_rejects_multiple_indices_and_bad_timestamps(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "g.csv"
            path.write_text("timestamp,index,utilization.gpu,memory.used\n"
                            "2026/12/03 10:00:00.000,1,50,1000\n")
            with self.assertRaises(ValueError):
                telemetry.gpu_samples(path)


class TrainingPlanTests(unittest.TestCase):
    def test_smoke_plan_saves_adapter_and_uses_real_halo(self):
        plan = build_sft_plan(CONFIG_PHASE2B, "/mnt/halo/biohalora/smoke", smoke=True, max_steps=2)
        self.assertEqual(plan["stage"], "smoke")
        joined = " ".join(plan["argv"])
        self.assertIn("halo launch sft", joined)
        self.assertIn("--max_steps=2", joined)
        self.assertIn("--save_strategy=steps", joined)
        self.assertIn("--save_only_model=false", joined)

    def test_relative_output_and_bad_gpus_rejected(self):
        with self.assertRaises(ValueError):
            build_sft_plan(CONFIG_PHASE2B, "relative/dir", smoke=True)
        with self.assertRaises(ValueError):
            build_sft_plan(CONFIG_PHASE2B, "/mnt/halo/x", gpus=0)

    def test_resume_adds_checkpoint_flag(self):
        plan = build_sft_plan(CONFIG_PHASE2B, "/mnt/halo/biohalora/sft",
                              resume_from="/mnt/halo/biohalora/sft/checkpoint-10")
        self.assertIn("--resume_from_checkpoint", plan["argv"])
        self.assertIn("/mnt/halo/biohalora/sft/checkpoint-10", plan["argv"])


class ResumableInferenceTests(unittest.TestCase):
    def _prompts(self, temp, count=3):
        path = Path(temp) / "p.jsonl"
        path.write_text("\n".join(json.dumps({"id": f"id-{i}", "prompt": "q"}) for i in range(count)) + "\n")
        return path

    def test_plan_allows_existing_when_resumable(self):
        with TemporaryDirectory() as temp:
            prompts = self._prompts(temp)
            output = Path(temp) / "out.jsonl"
            output.write_text(json.dumps({"id": "id-0", "response": "x"}) + "\n")
            with self.assertRaises(ValueError):
                build_plan(prompts, output)
            plan = build_plan(prompts, output, allow_existing=True)
            self.assertEqual(plan["count"], 3)

    def test_completed_ids_reads_and_validates(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "o.jsonl"
            out.write_text(json.dumps({"id": "a", "response": "1"}) + "\n" + json.dumps({"id": "b", "response": "2"}) + "\n")
            self.assertEqual(_completed_ids(out), {"a", "b"})
            out.write_text(json.dumps({"id": "a", "response": "1", "extra": 2}) + "\n")
            with self.assertRaises(ValueError):
                _completed_ids(out)

    def test_few_shot_messages_prepend_pairs(self):
        messages = _messages("real", [{"prompt": "ex-q", "response": "ex-a"}])
        self.assertEqual(messages[0], {"role": "user", "content": "ex-q"})
        self.assertEqual(messages[1], {"role": "assistant", "content": "ex-a"})
        self.assertEqual(messages[-1], {"role": "user", "content": "real"})

    def test_read_exemplars_requires_responses(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "e.jsonl"
            path.write_text(json.dumps({"id": "x", "prompt": "q", "response": "a"}) + "\n")
            self.assertEqual(read_exemplars(path, 1)[0]["response"], "a")
            with self.assertRaises(ValueError):
                read_exemplars(path, 2)


class EvaluationTests(unittest.TestCase):
    def _example(self, eid, value, domain="acid_base", kind="numeric"):
        example = {"id": eid, "domain": domain, "answer_kind": kind,
                   "expected": {"value": value, "unit": "M"}, "rtol": 1e-6, "atol": 1e-9}
        if kind == "invalid":
            example["expected"] = {"status": "invalid", "reason": "nonpositive_parameter"}
        return example

    def test_verified_accuracy_and_unit_component(self):
        examples = [self._example("a", 1.0), self._example("b", 2.0)]
        predictions = [{"id": "a", "response": json.dumps({"value": 1000.0, "unit": "mM"})},
                       {"id": "b", "response": json.dumps({"value": 2.0, "unit": "M"})}]
        report = evaluate(examples, predictions)
        self.assertEqual(report["overall"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
