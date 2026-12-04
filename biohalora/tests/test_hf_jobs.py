"""BioHaloRa HF payload isolation checks; no network, model or job execution."""

import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biohalora.conventions import BASE_TREE, initialize_checkout
from biohalora.hf_jobs import COMMIT, DIAGNOSE_FILES, EVAL_FILES, TRAIN_FILES, pinned, prepare, sha, verify


@unittest.skipIf(os.name == 'nt', 'file modes are not representable on Windows, so the tree differs')
class ValidationArchiveTests(unittest.TestCase):
    def test_validation_archive_initializes_as_the_official_git_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'train'
            prepare(target, 'train')
            extraction = Path(temp) / 'checkout'
            with tarfile.open(target/'validation'/'halo-base.tar.gz') as bundle:
                bundle.extractall(extraction, filter='data')
            tree = initialize_checkout(extraction)
            self.assertEqual(tree, BASE_TREE)


class HfPayloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_training_bundle_is_exact_commit_and_contains_no_holdouts_or_review(self):
        target = self.root / 'train'
        digest = prepare(target, 'train')
        manifest = verify(target, digest, 'train')
        self.assertEqual(manifest['source_commit'], COMMIT)
        self.assertEqual(len(TRAIN_FILES), 11)
        for path in TRAIN_FILES:
            content = (target/'source'/path).read_bytes()
            if path.endswith('.py'):
                self.assertEqual(content, Path(path).read_bytes().replace(b'\r\n', b'\n'))
            else:
                self.assertEqual(content, pinned(path))
        self.assertIn('biohalora/validate_config.py', manifest['source_overrides'])
        self.assertEqual(manifest['validation_base_commit'], 'e4048dd7cbbfbc71dacf58281fa0f9063675af9f')
        self.assertIn('validation/halo-base.tar.gz', manifest['files'])
        self.assertFalse(any('review' in path or 'eval' in path or 'challenge' in path for path in manifest['files']))
        rows = (target/'source/biohalora/data/phase2b/train_sft.jsonl').read_text().splitlines()
        self.assertEqual(len(rows), 2000)

    def test_payload_modification_extra_files_and_wrong_kind_fail(self):
        target = self.root / 'train'
        digest = prepare(target, 'train')
        with self.assertRaises(ValueError):
            verify(target, digest, 'eval')
        extra = target/'review.csv'
        extra.write_text('unapproved')
        with self.assertRaises(ValueError):
            verify(target, digest, 'train')
        extra.unlink()
        (target/'run.sh').write_text('changed')
        with self.assertRaises(ValueError):
            verify(target, digest, 'train')
        with self.assertRaises(ValueError):
            prepare(target, 'train')

    def test_evaluation_bundle_separate_and_frozen(self):
        target = self.root/'eval'
        digest = prepare(target, 'eval')
        manifest = verify(target, digest, 'eval')
        self.assertEqual(len([p for p in EVAL_FILES if p.endswith('.jsonl')]), 6)
        self.assertFalse(any('train_sft' in p or '/review/' in p for p in manifest['files']))
        record = json.loads(pinned('biohalora/data/manifest.json'))
        self.assertEqual(sha((target/'source/biohalora/data/eval.jsonl').read_bytes()), record['sha256']['eval.jsonl'])

    def test_explicit_commit_uses_committed_source_and_helpers_without_overlays(self):
        commit = 'a' * 40
        names = set(TRAIN_FILES + EVAL_FILES) | {'biohalora/hf_jobs.py', 'biohalora/hf_jobs_run.sh'}
        committed = {name: (b'# committed source differs from local checkout\n' if name.endswith(('.py', '.sh'))
                            else pinned(name)) for name in names}

        def read_commit(path, revision=COMMIT):
            if path in {'biohalora/data/manifest.json', 'biohalora/data/phase2b/manifest.json'}:
                self.assertEqual(revision, COMMIT)
                return pinned(path)
            self.assertEqual(revision, commit)
            return committed[path]

        for kind, allowed in [('train', TRAIN_FILES), ('eval', EVAL_FILES)]:
            target = self.root / kind
            with patch('biohalora.hf_jobs.pinned', side_effect=read_commit):
                digest = prepare(target, kind, commit)
            manifest = verify(target, digest, kind, commit)
            self.assertEqual(manifest['source_overrides'], {})
            for name in allowed:
                self.assertEqual((target / 'source' / name).read_bytes(), committed[name])
            self.assertEqual((target / 'payload.py').read_bytes(), committed['biohalora/hf_jobs.py'])
            self.assertEqual((target / 'run.sh').read_bytes(), committed['biohalora/hf_jobs_run.sh'])
            with self.assertRaises(ValueError):
                verify(target, digest, kind, 'b' * 40)

    def test_diagnose_bundle_adds_only_the_runtime_check_and_keeps_the_suite_intact(self):
        target = self.root / 'diagnose'
        digest = prepare(target, 'diagnose')
        manifest = verify(target, digest, 'diagnose')
        self.assertEqual(manifest['kind'], 'diagnose')
        self.assertEqual(set(DIAGNOSE_FILES), set(TRAIN_FILES) | {'biohalora/runtime_check.py'})
        self.assertEqual(len([p for p in manifest['files'] if p.startswith('source/biohalora/')]),
                         len(DIAGNOSE_FILES))
        self.assertIn('validation/halo-base.tar.gz', manifest['files'])
        self.assertEqual(manifest['validation_base_commit'], 'e4048dd7cbbfbc71dacf58281fa0f9063675af9f')
        self.assertEqual((target/'source/biohalora/conventions.py').read_bytes(),
                         Path('biohalora/conventions.py').read_bytes().replace(b'\r\n', b'\n'))

    def test_invalid_commit_rejected_before_git_access(self):
        with patch('biohalora.hf_jobs.subprocess.check_output') as git:
            for commit in ('HEAD', 'abc123', 'A' * 40, '--help', 'g' * 40):
                with self.assertRaises(ValueError):
                    prepare(self.root / 'invalid', 'train', commit)
                with self.assertRaises(ValueError):
                    pinned('biohalora/__init__.py', commit)
            git.assert_not_called()


if __name__ == '__main__':
    unittest.main()
