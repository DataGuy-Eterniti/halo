"""BioHaloRa remote plan contracts without launching a process or importing Halo."""

import ast
import shlex
import unittest
from pathlib import Path

from biohalora.remote import IMAGE, build_commands


class RemoteReadinessTests(unittest.TestCase):
    def test_hopper_plans_pin_image_offline_mode_and_single_gpu(self):
        for hardware in ("H100", "H200"):
            with self.subTest(hardware=hardware):
                plan = build_commands("/mnt/persistent disk", hardware)
                self.assertFalse(plan["executes"])
                for command in plan["commands"]:
                    tokens = shlex.split(command)
                    self.assertEqual(tokens[tokens.index("--image") + 1], IMAGE)
                    self.assertEqual(tokens[tokens.index("--gpus") + 1], "0")
                    self.assertEqual(tokens[tokens.index("--env-file") + 1], "none")
                    self.assertIn("HF_HUB_OFFLINE=1", tokens)
                    self.assertNotIn("--auto-pull", tokens)
                self.assertIn("--halo-schema", plan["commands"][1])

    def test_outputs_are_persistent_and_existing_runs_are_not_overwritten(self):
        plan = build_commands("/mnt/data", smoke=False, run_name="sft-001")
        command = plan["commands"][-1]
        self.assertIn("test ! -e /mnt/data/biohalora/sft-001", command)
        self.assertIn("test ! -e /mnt/data/biohalora/sft-001.console.log", command)
        self.assertIn("--output_dir=/mnt/data/biohalora/sft-001", command)
        self.assertTrue(command.endswith("> /mnt/data/biohalora/sft-001.console.log 2>&1"))
        self.assertEqual(plan["persistent_paths"]["hf_cache"], "/mnt/data/hf")
        self.assertIn("findmnt -T /mnt/data", plan["preflight_commands"])

    def test_temporary_and_unsafe_paths_are_rejected(self):
        for path in ("/tmp/data", "/var/tmp/data", "/dev/shm", "/proc/storage", "/run/data",
                     "//host/share", "/mnt/a\nb", "/workspace/run"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                build_commands(path)
        for name in ("../bad", "/absolute", "x/y", "x; false", ".", ".."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                build_commands("/mnt/data", run_name=name)

    def test_emitted_flags_exist_in_official_cli_source(self):
        source = Path("packages/whitehalo/src/whitehalo/cli.py").read_text(encoding="utf-8")
        declarations = {
            arg.value for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        }
        self.assertTrue({"--image", "--scratch", "--gpus", "--env-file", "--env", "-n", "--arch"}
                        <= declarations)
        planner = Path("packages/whitehalo/src/whitehalo/planner.py").read_text(encoding="utf-8")
        self.assertIn("container_path=scratch.mount_point", planner)
        self.assertIn('name="HF_HOME", value=f"{scratch_str}/hf"', planner)


if __name__ == "__main__":
    unittest.main()
