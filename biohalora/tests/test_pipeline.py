"""Focused integration tests for the GPU pipeline: payload, Linux paths, persistence, ordering."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biohalora import pipeline
from biohalora.hf_jobs import PIPELINE_FILES, TRAIN_FILES, prepare
from biohalora.training import build_plan


class PayloadCompletenessTests(unittest.TestCase):
    def test_training_and_telemetry_in_train_and_pipeline_payloads(self):
        self.assertIn("biohalora/training.py", TRAIN_FILES)
        self.assertIn("biohalora/telemetry.py", TRAIN_FILES)
        self.assertIn("biohalora/pipeline.py", PIPELINE_FILES)
        self.assertIn("biohalora/evaluate.py", PIPELINE_FILES)
        self.assertTrue(set(TRAIN_FILES).issubset(set(PIPELINE_FILES)))

    def test_prepared_pipeline_payload_holds_pipeline_modules(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "pipeline"
            # Export from the current working tree (kind uses working-tree .py content).
            digest = prepare(target, "pipeline")
            self.assertTrue(digest)
            for name in ("biohalora/training.py", "biohalora/telemetry.py", "biohalora/pipeline.py"):
                self.assertTrue((target / "source" / name).is_file(), name)


class LinuxPathTests(unittest.TestCase):
    def test_build_plan_requires_absolute_posix_output(self):
        plan = build_plan("biohalora/configs/sft_lora_phase2b.yaml", "/outputs/runs/x/smoke", smoke=True)
        self.assertTrue(plan["output_dir"].startswith("/outputs/"))
        with self.assertRaises(ValueError):
            build_plan("biohalora/configs/sft_lora_phase2b.yaml", "C:\\outputs\\x")


class PersistenceTests(unittest.TestCase):
    def test_persist_manifest_hashes_every_file_and_dry_runs(self):
        with TemporaryDirectory() as temp:
            adapter = Path(temp) / "checkpoint-2"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            result = pipeline.persist_directory(adapter, "hf://buckets/Eterniti/biohalora-runs/x", dry_run=True)
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["file_count"], 2)
            manifest = json.loads((adapter / ".persist-manifest.json").read_text())
            self.assertIn("adapter_config.json", manifest["files"])


class ExecutionOrderingTests(unittest.TestCase):
    def _fake_plan(self, stage, output_dir):
        def plan(config, output, smoke=False, resume_from=None, max_steps=None, gpus=1, seed=20261202):
            argv = ["halo", "launch", "sft", str(config), "--output_dir=" + str(output)]
            if smoke:
                argv.append(f"--max_steps={max_steps or 2}")
            return {"argv": argv, "stage": stage, "output_dir": str(output)}
        return plan

    def _fake_run_factory(self, calls, outputs, fail_at=None):
        def fake_run(argv, log_path):
            calls.append(list(argv))
            if fail_at is not None and len(calls) == fail_at:
                raise RuntimeError("injected failure")
            return 0
        return fake_run

    def test_stages_run_in_order(self):
        with TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run"
            cache = Path(temp) / "hf"
            cache.mkdir()
            calls = []

            def plan(config, output, smoke=False, resume_from=None, max_steps=None, gpus=1, seed=20261202):
                argv = ["halo", "launch", "sft", str(config), "--output_dir=" + str(output)]
                if smoke:
                    argv.append(f"--max_steps={max_steps or 2}")
                return {"argv": argv, "stage": "smoke" if smoke else "sft", "output_dir": str(output)}

            def fake_run(argv, log_path):
                calls.append(list(argv))
                if not any(a.startswith("--output_dir=") for a in argv):
                    return 0  # evaluation bash stage
                text = " ".join(argv)
                out = Path(next(a for a in argv if a.startswith("--output_dir=")).split("=", 1)[1])
                if "--max_steps=2" in text:
                    ckpt = out / "checkpoint-2"
                elif "--max_steps=3" in text:
                    ckpt = out / "checkpoint-3"
                elif "sft" in text:
                    ckpt = out / "checkpoint-9"
                else:
                    return 0
                ckpt.mkdir(parents=True, exist_ok=True)
                (ckpt / "adapter_config.json").write_text("{}")
                return 0

            with patch.object(pipeline, "build_plan", side_effect=plan), \
                    patch.object(pipeline, "_run", side_effect=fake_run), \
                    patch.object(pipeline, "persist_directory", return_value={"dry_run": True, "file_count": 1}), \
                    patch.object(pipeline, "build_script", return_value="echo ok\n"):
                manifest = pipeline.run_pipeline(run_dir, Path(temp), str(cache),
                                                 "biohalora/configs/sft_lora_phase2b.yaml")
            self.assertEqual(manifest["pipeline_order"], list(pipeline.STAGES))
            self.assertEqual([manifest["stages"][s]["status"] for s in pipeline.STAGES], ["passed"] * 6)
            self.assertIn("--max_steps=2", " ".join(calls[0]))

    def test_failure_stops_subsequent_stages(self):
        with TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run"
            cache = Path(temp) / "hf"
            cache.mkdir()
            calls = []

            def plan(config, output, smoke=False, resume_from=None, max_steps=None, gpus=1, seed=20261202):
                return {"argv": ["halo", "launch", "sft", str(config), "--output_dir=" + str(output)],
                        "stage": "smoke" if smoke else "sft", "output_dir": str(output)}

            with patch.object(pipeline, "build_plan", side_effect=plan), \
                    patch.object(pipeline, "_run", side_effect=self._fake_run_factory(calls, {}, fail_at=1)), \
                    patch.object(pipeline, "persist_directory", return_value={"dry_run": True}), \
                    patch.object(pipeline, "build_script", return_value="echo ok\n"), \
                    self.assertRaises(RuntimeError):
                pipeline.run_pipeline(run_dir, Path(temp), str(cache),
                                      "biohalora/configs/sft_lora_phase2b.yaml")
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
