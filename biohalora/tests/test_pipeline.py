"""Focused integration tests for the GPU pipeline: payload, Linux paths, persistence, ordering."""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from biohalora import pipeline
from biohalora.hf_jobs import PIPELINE_FILES, TRAIN_FILES, prepare
from biohalora.training import build_plan


class PayloadCompletenessTests(unittest.TestCase):
    def test_training_and_telemetry_in_train_and_pipeline_payloads(self):
        self.assertIn("biohalora/training.py", TRAIN_FILES)
        self.assertIn("biohalora/telemetry.py", TRAIN_FILES)
        self.assertIn("biohalora/pipeline.py", PIPELINE_FILES)
        self.assertIn("biohalora/evaluate.py", PIPELINE_FILES)
        self.assertIn("biohalora/configs/sft_lora_v2.yaml", PIPELINE_FILES)
        self.assertIn("biohalora/data/phase2b/train_sft_v2.jsonl", PIPELINE_FILES)
        self.assertTrue(set(TRAIN_FILES).issubset(set(PIPELINE_FILES)))

    def test_prepared_pipeline_payload_holds_pipeline_modules(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "pipeline"
            # Export from the current working tree (kind uses working-tree .py content).
            digest = prepare(target, "pipeline")
            self.assertTrue(digest)
            for name in ("biohalora/training.py", "biohalora/telemetry.py", "biohalora/pipeline.py"):
                self.assertTrue((target / "source" / name).is_file(), name)


class RunLogDirectoryTests(unittest.TestCase):
    def test_run_creates_a_previously_nonexistent_log_parent(self):
        with TemporaryDirectory() as temp:
            log_path = Path(temp) / "nested" / "stage" / "console.log"
            self.assertFalse(log_path.parent.exists())
            pipeline._run([sys.executable, "-c", "print('subprocess-ok')"], log_path)
            self.assertTrue(log_path.is_file())
            self.assertIn("subprocess-ok", log_path.read_text(encoding="utf-8"))


class RemoteLayoutTests(unittest.TestCase):
    def test_effective_config_resolves_dataset_and_checkpoint_paths(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "mounted" / "source"
            dataset = source / "biohalora/data/phase2b/train_sft.jsonl"
            dataset.parent.mkdir(parents=True)
            dataset.write_text("{}\n")
            config = base / "committed.yaml"
            config.write_text(Path("biohalora/configs/sft_lora_phase2b.yaml").read_text())
            workspace = base / "workspace"
            workspace.mkdir()
            previous = os.getcwd()
            os.chdir(workspace)
            try:
                stage = base / "outputs/runs/pipeline-004/smoke"
                checkpoints = stage / "checkpoints"
                effective = pipeline._effective_config(config, stage, source, checkpoints)
                rendered = yaml.safe_load(effective.read_text())
                self.assertEqual(rendered["dataset"], [str(dataset).replace("\\", "/")])
                self.assertEqual(Path(rendered["output_dir"]).as_posix(), checkpoints.as_posix())
                self.assertTrue(effective.is_file())
                self.assertEqual(effective.parent, stage)
                committed = yaml.safe_load(config.read_text())
                self.assertEqual(committed["dataset"], ["biohalora/data/phase2b/train_sft.jsonl"])
                self.assertEqual(committed["output_dir"], "/tmp/biohalora/phase2b/checkpoints")
            finally:
                os.chdir(previous)


class HaloSingleProcessContractTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Halo import requires the training image")
    def test_one_dataset_worker_disables_halo_map_multiprocessing(self):
        env = dict(os.environ, HALO_DATASET_NUM_PROC="1")
        code = (
            "from halo.data.pipeline.coordinated_map import DATASET_NUM_PROC, _maps_in_workers;"
            "assert DATASET_NUM_PROC == 1;"
            "assert _maps_in_workers(DATASET_NUM_PROC) is False"
        )
        subprocess.run([sys.executable, "-c", code], env=env, check=True,
                       cwd=Path(__file__).resolve().parents[2])

    def test_job_launcher_and_runner_pin_single_process_preprocessing(self):
        root = Path(__file__).resolve().parents[1]
        runner = (root / "hf_jobs_run.sh").read_text(encoding="utf-8")
        launcher = (root / "hf_jobs_commands.sh").read_text(encoding="utf-8")
        self.assertIn("export HALO_DATASET_NUM_PROC=1", runner)
        self.assertIn("-e HALO_DATASET_NUM_PROC=1", launcher)


class ProvenanceMetadataTests(unittest.TestCase):
    def test_batched_and_resumable_metadata_carry_every_pair_field(self):
        from biohalora import compare, infer
        with TemporaryDirectory() as temp:
            model = Path(temp) / "model"
            model.mkdir()
            plan = {field: "x" for field in compare.PAIR_FIELDS}
            plan.update({"adapter": None, "model": str(model), "seed": 1, "dataset_sha256": "d"})
            with patch.object(infer.importlib.metadata, "version", return_value="0"):
                records = [
                    infer._provenance_metadata(plan, torch_version="t", transformers_version="tr",
                                               halo_version="1.3.0", gpu="H200", batched=False,
                                               predictions_sha256="p"),
                    infer._provenance_metadata(plan, torch_version="t", transformers_version="tr",
                                               halo_version="1.3.0", gpu="H200", batched=True,
                                               predictions_sha256="p"),
                ]
        for record in records:
            for field in compare.PAIR_FIELDS:
                self.assertIn(field, record)
            self.assertEqual(record["attention"], "sdpa")
            self.assertEqual(record["peft_version"], "0")


class EvaluationSummarySchemaTests(unittest.TestCase):
    def test_summary_reads_compare_pair_schema(self):
        def report(accuracy):
            return {"overall": {"accuracy": accuracy},
                    "domains": {"d": {"accuracy": accuracy}},
                    "difficulties": {"basic": {"accuracy": accuracy}},
                    "answer_kinds": {"numeric": {"accuracy": accuracy}},
                    "invalid_assumptions": {"count": 0}, "numeric_errors": {"count": 0}}
        pair = {"seed": 1, "base": report(0.2), "lora": report(0.3),
                "accuracy_deltas": {"domains": {"d": 0.1}, "difficulties": {"basic": 0.1},
                                    "answer_kinds": {"numeric": 0.1}, "domain_difficulties": {}},
                "overall_accuracy_delta": 0.1, "paired_items": []}
        comparison = {"base_accuracy_mean": 0.2, "lora_accuracy_mean": 0.3,
                      "accuracy_delta": 0.1, "regression_detected": False, "pairs": [pair]}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x-comparison.json").write_text(json.dumps(comparison))
            with patch.object(pipeline, "EVALUATIONS", {"x": ("d", "p")}):
                summary = pipeline._evaluation_summary(root)
        self.assertEqual(summary["x"]["status"], "measured")
        self.assertEqual(summary["x"]["base_accuracy"], 0.2)
        self.assertEqual(summary["x"]["lora_accuracy"], 0.3)
        self.assertAlmostEqual(summary["x"]["domain_accuracy"]["d"], 0.3)
        self.assertAlmostEqual(summary["x"]["domain_delta"]["d"], 0.1)


class LinuxPathTests(unittest.TestCase):
    def test_resume_checkpoint_uses_halo_key_value_form(self):
        plan = build_plan("biohalora/configs/sft_lora_phase2b.yaml", "/outputs/runs/x/smoke",
                          resume_from="/outputs/runs/x/smoke/checkpoints/checkpoint-2", max_steps=3)
        self.assertIn("--resume_from_checkpoint=/outputs/runs/x/smoke/checkpoints/checkpoint-2",
                      plan["argv"])
        self.assertFalse(any(arg == "--resume_from_checkpoint" for arg in plan["argv"]))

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
                    patch.object(pipeline, "build_script", return_value="echo ok\n"), \
                    patch.object(pipeline, "_evaluation_problems", return_value=[]):
                manifest = pipeline.run_pipeline(run_dir, Path(temp), str(cache),
                                                 "biohalora/configs/sft_lora_phase2b.yaml")
            self.assertEqual(manifest["pipeline_order"], list(pipeline.STAGES))
            self.assertEqual([manifest["stages"][s]["status"] for s in pipeline.STAGES], ["passed"] * 6)
            self.assertIn("--max_steps=2", " ".join(calls[0]))
            self.assertTrue(Path(manifest["stages"]["smoke"]["adapter"]).is_dir())
            for stage in ("smoke", "sft", "evaluation"):
                self.assertTrue((run_dir / stage).is_dir(), stage)
            self.assertTrue((run_dir / "experiment-summary.json").is_file())
            self.assertTrue((run_dir / "checksums.json").is_file())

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


class ResumeAndIsolationTests(unittest.TestCase):
    def test_resume_skips_completed_stages_and_uses_recorded_adapter(self):
        with TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run"
            cache = Path(temp) / "hf"
            cache.mkdir()
            adapter = run_dir / "sft" / "checkpoints" / "checkpoint-9"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text("{}")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            for stage in ("smoke", "verify"):
                (run_dir / f"{stage}.json").write_text(json.dumps(
                    {"stage": stage, "status": "passed", "adapter": str(adapter)}))
            (run_dir / "sft.json").write_text(json.dumps(
                {"stage": "sft", "status": "passed", "adapter": str(adapter), "trainer_state": None}))
            evaluation = run_dir / "evaluation"
            evaluation.mkdir()
            for name in pipeline.EVALUATIONS:
                (evaluation / f"{name}-comparison.json").write_text("{}")
            (run_dir / "evaluate.json").write_text(json.dumps({"stage": "evaluate", "status": "passed"}))
            with patch.object(pipeline, "_evaluation_summary", return_value={}), \
                    patch.object(pipeline, "_evaluation_problems", return_value=[]), \
                    patch.object(pipeline, "_run") as run, \
                    patch.object(pipeline, "persist_directory", return_value={"dry_run": True}), \
                    patch.object(pipeline, "build_script", return_value="echo ok\n"), \
                    patch.object(pipeline, "_gpu_sampler", side_effect=lambda path: (_ for _ in ()).throw(
                        AssertionError("training must not rerun"))):
                manifest = pipeline.run_pipeline(run_dir, Path(temp), str(cache), "config.yaml", resume=True)
            run.assert_not_called()
            self.assertTrue(manifest["stages"]["smoke"]["resumed"])
            self.assertTrue(manifest["stages"]["sft"]["resumed"])
            self.assertTrue((run_dir / "experiment-summary.json").is_file())
            self.assertTrue((run_dir / "checksums.json").is_file())

    def test_baseline_side_never_receives_the_adapter(self):
        from biohalora.experiment import build_script
        script = build_script("/outputs/adapter", "/outputs/eval")
        lines = [line for line in script.splitlines() if "biohalora.infer" in line]
        self.assertEqual(len(lines), 18)
        self.assertEqual(sum("--adapter" in line for line in lines), 9)
        self.assertTrue(all("/base-" not in line for line in lines if "--adapter" in line))
        self.assertTrue(all("--adapter" in line for line in lines if "/lora-" in line))

    def test_frozen_evaluation_files_match_their_manifests(self):
        import hashlib
        root = Path(__file__).resolve().parents[1]
        frozen = json.loads((root / "data/manifest.json").read_text())
        phase2b = json.loads((root / "data/phase2b/manifest.json").read_text())
        self.assertEqual(hashlib.sha256((root / "data/eval.jsonl").read_bytes()).hexdigest(),
                         frozen["sha256"]["eval.jsonl"])
        for name in ("challenge.jsonl", "regression.jsonl"):
            self.assertEqual(hashlib.sha256((root / "data/phase2b" / name).read_bytes()).hexdigest(),
                             phase2b["sha256"][name])


class ResumedEvaluationValidationTests(unittest.TestCase):
    def test_missing_predictions_ids_and_reports_are_rejected(self):
        import hashlib
        with TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            (source / "data").mkdir(parents=True)
            (source / "data/p.jsonl").write_text('{"id":"p1","prompt":"q"}\n')
            (source / "data/ds.jsonl").write_text('{"id":"p1"}\n')
            evaluation = Path(temp) / "evaluation"
            evaluation.mkdir()
            with patch.object(pipeline, "EVALUATIONS", {"x": ("data/ds.jsonl", "data/p.jsonl")}), \
                    patch.object(pipeline, "SEEDS", (1,)):
                self.assertTrue(pipeline._evaluation_problems(source, evaluation))
                for side in ("base", "lora"):
                    prediction = evaluation / "x" / f"{side}-1.jsonl"
                    prediction.parent.mkdir(parents=True, exist_ok=True)
                    prediction.write_text('{"id":"p1","response":"{}"}\n')
                    metadata = {"execution_state": "executed",
                                "predictions_sha256": hashlib.sha256(prediction.read_bytes()).hexdigest(),
                                "adapter": None if side == "base" else "/outputs/a",
                                "adapter_sha256": None if side == "base" else "abc"}
                    prediction.with_suffix(".metadata.json").write_text(json.dumps(metadata))
                (evaluation / "x-comparison.json").write_text(json.dumps(
                    {"pairs": [{}], "dataset_sha256": hashlib.sha256(
                        (source / "data/ds.jsonl").read_bytes()).hexdigest()}))
                self.assertEqual(pipeline._evaluation_problems(source, evaluation), [])
                (evaluation / "x" / "base-1.jsonl").write_text('{"id":"wrong","response":"{}"}\n')
                self.assertTrue(pipeline._evaluation_problems(source, evaluation))


class ScientificExportTests(unittest.TestCase):
    def test_numeric_error_and_invalid_assumption_metrics(self):
        from biohalora.evaluate import evaluate
        examples = [
            {"id": "n", "domain": "d", "difficulty": "basic", "answer_kind": "numeric",
             "expected": {"value": 10.0, "unit": "mM"}, "rtol": 1e-6, "atol": 1e-8},
            {"id": "i", "domain": "d", "difficulty": "advanced", "answer_kind": "invalid",
             "expected": {"status": "invalid", "reason": "nonpositive_parameter"},
             "rtol": 1e-6, "atol": 1e-8},
        ]
        predictions = [
            {"id": "n", "response": json.dumps({"value": 12.0, "unit": "mM"})},
            {"id": "i", "response": json.dumps({"status": "invalid", "reason": "nonpositive_parameter"})},
        ]
        report = evaluate(examples, predictions)
        self.assertEqual(report["numeric_errors"]["count"], 1)
        self.assertAlmostEqual(report["numeric_errors"]["absolute"]["mean"], 2.0)
        self.assertEqual(report["invalid_assumptions"]["detection_rate"], 1.0)
        self.assertEqual(report["invalid_assumptions"]["false_accepts"], 0)

    def test_uncertainty_distinguishes_inference_seeds_from_training_replicas(self):
        pairs = []
        for seed in (1, 2, 3):
            pairs.append({"seed": seed, "paired_items": [
                {"base_correct": True, "lora_correct": True},
                {"base_correct": False, "lora_correct": True}]})
        result = pipeline._paired_uncertainty(pairs)
        self.assertEqual(result["seeds"], 3)
        self.assertEqual(result["mcnemar"] if "mcnemar" in result else
                         result["per_seed"][0]["mcnemar"]["lora_only_correct"], 1)
        self.assertIn("not independent training replication", result["interpretation"])


if __name__ == "__main__":
    unittest.main()
