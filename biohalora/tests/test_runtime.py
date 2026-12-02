"""BioHaloRa inference planning and remote command isolation checks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from biohalora.infer import MODEL, REVISION, build_plan, example_seed, execute, read_prompts
from biohalora.remote import build_commands


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.prompts = self.root / "prompts.jsonl"
        self.prompts.write_text('{"id":"one","prompt":"Compute 2+2."}\n', encoding="utf-8")
        self.output = self.root / "base.jsonl"

    def test_plan_never_imports_model_packages_or_writes(self):
        with patch("biohalora.infer.importlib.import_module", side_effect=AssertionError("Heavy import")):
            plan = build_plan(self.prompts, self.output)
        self.assertEqual(plan["model"], MODEL)
        self.assertEqual(plan["revision"], REVISION)
        self.assertTrue(plan["local_files_only"])
        self.assertEqual(plan["execution_state"], "planned")
        self.assertTrue(plan["generation"]["do_sample"])
        self.assertFalse(self.output.exists())

    def test_gold_and_duplicate_ids_refused(self):
        for content in (
            '{"id":"one","prompt":"P","expected":4}\n',
            '{"id":"one","prompt":"P"}\n{"id":"one","prompt":"Q"}\n',
            '{"id":"one","prompt":""}\n',
            '',
        ):
            with self.subTest(content=content):
                self.prompts.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_prompts(self.prompts)

    def test_wrong_halo_version_stops_before_model_import(self):
        plan = build_plan(self.prompts, self.output)
        with patch("biohalora.infer.importlib.metadata.version", return_value="1.4.0"), \
                patch("biohalora.infer.importlib.import_module", side_effect=AssertionError("Heavy import")):
            with self.assertRaisesRegex(RuntimeError, "requires Halo 1.3.0"):
                execute(plan)

    def test_invalid_generation_and_remote_models_refused(self):
        for kwargs in ({"temperature": float("nan")}, {"temperature": -1},
                       {"max_new_tokens": 0}, {"seed": -1}, {"revision": "main"},
                       {"model": "another/hub-model"}, {"adapter": "missing/adapter"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_plan(self.prompts, self.output, **kwargs)

    def test_existing_outputs_and_prompt_overwrite_refused(self):
        with self.assertRaises(ValueError):
            build_plan(self.prompts, self.prompts)
        self.output.write_text("existing", encoding="utf-8")
        with self.assertRaises(ValueError):
            build_plan(self.prompts, self.output)
        self.assertEqual(self.output.read_text(), "existing")

    def test_per_example_randomness_is_stable_and_distinct(self):
        self.assertEqual(example_seed(42, "one"), example_seed(42, "one"))
        self.assertNotEqual(example_seed(42, "one"), example_seed(43, "one"))
        self.assertNotEqual(example_seed(42, "one"), example_seed(42, "two"))

    def test_plan_cli_and_greedy(self):
        result = subprocess.run(
            [sys.executable, "-m", "biohalora.infer", "--prompts", str(self.prompts),
             "--output", str(self.output), "--plan", "--greedy"],
            check=True, capture_output=True, text=True,
        )
        plan = json.loads(result.stdout)
        self.assertFalse(plan["generation"]["do_sample"])
        self.assertFalse(self.output.exists())

    def test_remote_plan_is_quoted_persistent_and_never_executes(self):
        plan = build_commands("/mnt/persistent disk", "H200")
        self.assertFalse(plan["executes"])
        self.assertIn("hopper-1.3.0", plan["image"])
        self.assertIn("--max_steps=2", plan["commands"][-1])
        self.assertIn("'/mnt/persistent disk'", plan["commands"][-1])
        self.assertNotIn("--max_steps", build_commands("/data", smoke=False)["commands"][-1])
        for path in ("/", "relative", "/data/../elsewhere"):
            with self.assertRaises(ValueError):
                build_commands(path)


if __name__ == "__main__":
    unittest.main()
