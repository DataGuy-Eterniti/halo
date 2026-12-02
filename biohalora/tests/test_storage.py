"""BioHaloRa persistence probes with a fake API; no remote writes or downloads."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from biohalora.storage import PROBE, verify_private_buckets, verify_probe, verify_run


class ProbeApi:
    private = True
    missing = False
    content = PROBE

    def bucket_info(self, name):
        return SimpleNamespace(id=name, private=self.private)

    def get_bucket_paths_info(self, bucket, paths):
        return [] if self.missing else [SimpleNamespace(path=paths[0], size=len(PROBE))]

    def download_bucket_files(self, bucket, files, raise_on_missing_files):
        if not raise_on_missing_files:
            raise AssertionError("Missing probe must fail")
        Path(files[0][1]).write_bytes(self.content)


class StorageTests(unittest.TestCase):
    def test_mount_records_read_back_through_api_and_failed_runs_rejected(self):
        class RunApi(ProbeApi):
            data = {"exit-code.txt": b"0\n", "input-manifest.json": b"manifest",
                    "console.log": b"actual output", "preflight-passed.json": b"manifest"}

            def get_bucket_paths_info(self, bucket, paths):
                return [SimpleNamespace(path=p, size=len(self.data[Path(p).name])) for p in paths]

            def download_bucket_files(self, bucket, files, raise_on_missing_files):
                for entry, target in files:
                    Path(target).write_bytes(self.data[Path(entry.path).name])

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_bytes(b"manifest")
            api = RunApi()
            self.assertEqual(len(verify_run(api, "Eterniti", "preflight-001", manifest,
                                            "preflight")["remote_records_verified"]), 4)
            api.data["exit-code.txt"] = b"1\n"
            with self.assertRaises(ValueError):
                verify_run(api, "Eterniti", "preflight-001", manifest, "preflight")
            with self.assertRaises(ValueError):
                verify_run(api, "Eterniti", "../escape", manifest, "preflight")

    def test_private_api_readback_succeeds(self):
        self.assertTrue(verify_probe(ProbeApi(), "Eterniti")["remote_probe_verified"])

    def test_public_wrong_owner_and_missing_probe_fail(self):
        api = ProbeApi()
        with self.assertRaises(ValueError):
            verify_private_buckets(api, "wrong-owner")
        api.private = False
        with self.assertRaises(ValueError):
            verify_probe(api, "Eterniti")
        api.private, api.missing = True, True
        with self.assertRaises(ValueError):
            verify_probe(api, "Eterniti")

    def test_tampered_content_and_weight_download_paths_fail(self):
        api = ProbeApi()
        api.content = b"different remote contents"
        with self.assertRaises(ValueError):
            verify_probe(api, "Eterniti")
        with self.assertRaises(ValueError):
            verify_probe(ProbeApi(), "Eterniti", "model.safetensors")


if __name__ == "__main__":
    unittest.main()
