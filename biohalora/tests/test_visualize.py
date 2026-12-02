"""BioHaloRa plot integrity checks; synthetic performance fixtures stay temporary."""

import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from biohalora import visualize as viz
from biohalora.compare import PAIR_FIELDS, compare_runs
from biohalora.experiment import SEEDS


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_counts_are_derived_and_unclassified_is_preserved(self):
        summary = viz.summarize(viz.load_datasets())
        self.assertEqual([r["count"] for r in summary.values()], [200, 100, 2000, 200, 100])
        self.assertEqual(list(summary["train"]["domains"].values()), [400] * 5)
        self.assertEqual(summary["frozen"]["difficulties"], {"unclassified": 100})
        self.assertEqual(summary["train"]["answer_kinds"], {"invalid": 250, "numeric": 1750})
        self.assertEqual(summary["challenge"]["answer_kinds"], {"invalid": 50, "numeric": 150})

    def test_hash_drift_is_rejected_before_plotting(self):
        target = self.root / "biohalora/data"
        shutil.copytree(viz.ROOT / "biohalora/data", target)
        with (target / "eval_prompts.jsonl").open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Frozen artifact"):
            viz.load_datasets(self.root)

    @unittest.skipIf(viz.matplotlib is None, "Optional Matplotlib is unavailable")
    def test_exports_reproduce_and_never_fabricate_performance(self):
        first, second = self.root / "first", self.root / "second"
        manifest = viz.generate(first)
        self.assertEqual(len(manifest["figures"]), 8)
        self.assertEqual(manifest["measured_evaluations"], [])
        self.assertIn("training_loss", manifest["unavailable"])
        self.assertEqual(manifest, viz.generate(second))
        for name in manifest["figures"]:
            content = (first / name).read_bytes()
            self.assertEqual(content, (second / name).read_bytes())
            if name.endswith(".png"):
                self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))
            else:
                self.assertTrue(ET.fromstring(content).tag.endswith("svg"))
                self.assertTrue(all(line == line.rstrip() for line in content.splitlines()))
        (first / "manifest.json").write_text("human edits", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Refusing to replace"):
            viz.generate(first)
        self.assertEqual((first / "manifest.json").read_text(), "human edits")

    def _bundle(self):
        # Deliberately synthetic unit-test predictions, never research outputs.
        data = self.root / "fixture-data.jsonl"
        prompts = self.root / "fixture-prompts.jsonl"
        row = {"id": "fixture", "prompt": "Fixture only", "domain": "general", "difficulty": "basic",
               "expected": {"value": 1, "unit": "1"}, "rtol": 0, "atol": 0}
        data.write_text(json.dumps(row) + "\n", encoding="utf-8")
        prompts.write_text(json.dumps({"id": row["id"], "prompt": row["prompt"]}) + "\n", encoding="utf-8")
        paths = {side: [] for side in ("base", "lora")}
        folder = self.root / "frozen"
        folder.mkdir()
        for side in paths:
            for index, seed in enumerate(SEEDS):
                path = folder / f"{side}-{seed}.jsonl"
                response = json.dumps({"value": int(side == "base" or index == 0), "unit": "1"})
                path.write_text(json.dumps({"id": "fixture", "response": response}) + "\n", encoding="utf-8")
                meta = dict.fromkeys(PAIR_FIELDS, "unit-test-fixture")
                meta.update(seed=seed, execution_state="executed", adapter="fixture" if side == "lora" else None,
                            adapter_sha256="fixture" if side == "lora" else None,
                            dataset_sha256=viz.digest(prompts), predictions_sha256=viz.digest(path))
                path.with_suffix(".metadata.json").write_text(json.dumps(meta), encoding="utf-8")
                paths[side].append(path)
        report = compare_runs(data, prompts, paths["base"], paths["lora"])
        (self.root / "frozen-comparison.json").write_text(json.dumps(report), encoding="utf-8")
        return {"frozen": (str(data), str(prompts))}, report

    def test_partial_planned_and_tampered_results_are_rejected(self):
        mapping, report = self._bundle()
        with patch.object(viz, "EVALUATIONS", mapping):
            reports, sources = viz.load_comparisons(self.root)
            self.assertEqual(reports["frozen"], report)
            self.assertEqual(len(sources), 13)
            target = self.root / "frozen-comparison.json"
            report["base_accuracy_mean"] = 0.5
            target.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recomputed"):
                viz.load_comparisons(self.root)
            target.unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                viz.load_comparisons(self.root)
            target.write_text("{}", encoding="utf-8")
            meta_path = self.root / "frozen" / f"base-{SEEDS[0]}.metadata.json"
            meta = json.loads(meta_path.read_text())
            meta["execution_state"] = "planned"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "executed"):
                viz.load_comparisons(self.root)

    def test_metadata_seed_must_match_protocol_not_just_filename(self):
        mapping, _ = self._bundle()
        for side in ("base", "lora"):
            for index, seed in enumerate(SEEDS):
                path = self.root / "frozen" / f"{side}-{seed}.metadata.json"
                meta = json.loads(path.read_text())
                meta["seed"] = index + 42
                path.write_text(json.dumps(meta), encoding="utf-8")
        with patch.object(viz, "EVALUATIONS", mapping), self.assertRaisesRegex(ValueError, "protocol"):
            viz.load_comparisons(self.root)

    @unittest.skipIf(viz.matplotlib is None, "Optional Matplotlib is unavailable")
    def test_performance_plots_preserve_negative_changes_and_sd(self):
        _, report = self._bundle()
        figures = [viz.plot_accuracy({"frozen": report}), viz.plot_retention(report),
                   viz.plot_group_performance(report, "difficulties", "Fixture difficulty"),
                   viz.plot_error_taxonomy(report, "Fixture"), viz.plot_seed_uncertainty({"frozen": report})]
        self.assertAlmostEqual(figures[0].axes[0].patches[0].get_height(), 100)
        self.assertAlmostEqual(figures[0].axes[0].patches[1].get_height(), 100 / 3)
        self.assertLess(figures[0].axes[0].get_ylim()[0], -24)
        self.assertLess(figures[-1].axes[0].get_ylim()[0], -100)
        for fig in figures:
            fig.clear()

    def test_telemetry_requires_executed_hash_bound_finite_samples(self):
        state, gpu, meta_path = [self.root / name for name in ("state.json", "gpu.csv", "run.json")]
        state.write_text('{"log_history":[{"step":1,"loss":2.1},{"step":2,"loss":1.2}]}', encoding="utf-8")
        gpu.write_text("timestamp, index, utilization.gpu [%], memory.used [MiB]\n"
                       "2026/12/02 10:00:00.000, 0, 80, 2048\n2026/12/02 10:00:01.000, 0, 90, 3072\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "run-metadata"):
            viz.load_telemetry(state)
        meta = {"project": "BioHaloRa", "execution_state": "executed", "hardware": "H100", "halo_version": "1.3.0",
                "trainer_state_sha256": viz.digest(state), "gpu_csv_sha256": viz.digest(gpu)}
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        loss, samples, _ = viz.load_telemetry(state, gpu, meta_path)
        self.assertEqual(loss, [(1, 2.1), (2, 1.2)])
        self.assertEqual(samples[-1], (1, 90, 3072))
        if viz.matplotlib is not None:
            for fig in (viz.plot_training_loss(loss), viz.plot_gpu_utilization(samples)):
                fig.clear()
        state.write_text('{"log_history":[{"step":1,"loss":NaN}]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash"):
            viz.load_telemetry(state, gpu, meta_path)
        meta["trainer_state_sha256"] = viz.digest(state)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaises(ValueError):
            viz.load_telemetry(state, gpu, meta_path)


if __name__ == "__main__":
    unittest.main()
