"""BioHaloRa model-cache integrity checks using tiny local fixture files only."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biohalora.cache import INVENTORY, MAX_SNAPSHOT_BYTES, build_plan, provision, verify_file, verify_snapshot


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _snapshot(self):
        contents = {
            "model-00001-of-00001.safetensors": b"fixture tensor bytes",
            "config.json": b'{"model_type":"fixture"}',
            "model.safetensors.index.json": json.dumps({
                "metadata": {"total_size": 20},
                "weight_map": {"fixture.weight": "model-00001-of-00001.safetensors"},
            }).encode(),
        }
        inventory = {}
        for name, content in contents.items():
            (self.root / name).write_bytes(content)
            if name.endswith(".safetensors"):
                inventory[name] = (len(content), "sha256", hashlib.sha256(content).hexdigest())
            else:
                blob = f"blob {len(content)}\0".encode() + content
                inventory[name] = (len(content), "git-sha1", hashlib.sha1(blob).hexdigest())
        return inventory

    def test_default_plan_never_downloads_imports_models_or_creates_files(self):
        with patch("biohalora.cache.urlopen", side_effect=AssertionError("Network forbidden")), \
                patch("biohalora.cache._require_storage", side_effect=AssertionError("No writes")):
            plan = provision()
        self.assertEqual(plan["execution_state"], "planned")
        self.assertEqual(len(plan["inventory"]), 13)
        self.assertLess(plan["snapshot_bytes"], MAX_SNAPSHOT_BYTES)
        self.assertIn("/outputs/hf/hub/models--Qwen--", plan["snapshot"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_complete_snapshot_and_both_hash_algorithms(self):
        inventory = self._snapshot()
        report = verify_snapshot(self.root, inventory, tensor_bytes=20)
        self.assertEqual(report["execution_state"], "verified")
        self.assertEqual(report["verified_files"], 3)
        for name, spec in inventory.items():
            verify_file(self.root / name, spec)

    def test_corruption_truncation_and_extra_files_fail(self):
        inventory = self._snapshot()
        path = self.root / "config.json"
        original = path.read_bytes()
        path.write_bytes(b"!" + original[1:])
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_snapshot(self.root, inventory, tensor_bytes=20)
        path.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, "size"):
            verify_snapshot(self.root, inventory, tensor_bytes=20)
        path.write_bytes(original)
        (self.root / "extra").write_text("unexpected")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            verify_snapshot(self.root, inventory, tensor_bytes=20)

    def test_index_must_refer_to_all_and_only_inventory_shards(self):
        inventory = self._snapshot()
        path = self.root / "model.safetensors.index.json"
        document = json.loads(path.read_text())
        document["weight_map"]["fixture.weight"] = "missing.safetensors"
        content = json.dumps(document).encode()
        path.write_bytes(content)
        inventory[path.name] = (len(content), "git-sha1", hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest())
        with self.assertRaisesRegex(ValueError, "Shard index"):
            verify_snapshot(self.root, inventory, tensor_bytes=20)

    def test_execution_guard_precedes_any_download(self):
        with patch("biohalora.cache.platform.system", return_value="Windows"), \
                patch("biohalora.cache.urlopen", side_effect=AssertionError("Network forbidden")), \
                self.assertRaisesRegex(RuntimeError, "Linux"):
            provision(execute=True)
        with patch("biohalora.cache.platform.system", return_value="Linux"), \
                patch("biohalora.cache.os.path.ismount", return_value=False), \
                patch("biohalora.cache.urlopen", side_effect=AssertionError("Network forbidden")), \
                self.assertRaisesRegex(RuntimeError, "mount"):
            provision(execute=True)
        for root in ("/", "/outputs", "/outputs/../etc", "relative", "/workspace/hf"):
            with self.assertRaises(ValueError):
                build_plan(root)

    def test_symlinks_are_rejected_before_reading(self):
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(ValueError, "symlink"):
            verify_file(self.root / "config.json", INVENTORY["config.json"])


if __name__ == "__main__":
    unittest.main()
