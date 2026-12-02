"""BioHaloRa official validation archive and fail-closed collection checks."""

import hashlib
import io
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biohalora.conventions import collected_count, extract_archive, junit_counts, run_pytest


class ConventionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_collection_requires_positive_summary(self):
        self.assertEqual(collected_count("tests/test_a.py::test_ok\n\n127 tests collected in 0.21s\n"), 127)
        for output in ("0 tests collected in 0.1s", "no tests collected", "collected 0 items", "1 test collected\n2 tests collected"):
            with self.assertRaises(ValueError):
                collected_count(output)

    def test_junit_failures_errors_empty_and_all_skipped_are_not_success(self):
        target = self.root / "report.xml"
        target.write_text('<testsuites><testsuite><testcase name="a"/><testcase name="b"><skipped/></testcase></testsuite></testsuites>')
        self.assertEqual(junit_counts(target), {"cases": 2, "failures": 0, "errors": 0, "skipped": 1})
        for content in ('<testsuites/>', '<testsuite><testcase><skipped/></testcase></testsuite>',
                        '<testsuite><testcase><failure/></testcase></testsuite>',
                        '<testsuite><testcase><error/></testcase></testsuite>'):
            target.write_text(content)
            with self.assertRaises(ValueError):
                junit_counts(target)

    def test_pytest_nonzero_exit_propagates_and_keeps_log(self):
        target = self.root / "collection.log"

        def failed(command, **kwargs):
            kwargs['stdout'].write('collection failed\n')
            return subprocess.CompletedProcess(command, 5)

        with patch('biohalora.conventions.subprocess.run', side_effect=failed), patch('sys.stdout', new_callable=io.StringIO), self.assertRaises(subprocess.CalledProcessError) as error:
            run_pytest(['--collect-only'], self.root, {}, target)
        self.assertEqual(error.exception.returncode, 5)
        self.assertEqual(target.read_text(), 'collection failed\n')

    def test_archive_tampering_is_rejected_before_extraction(self):
        archive = self.root / 'archive.tar.gz'
        archive.write_bytes(b'not an official archive')
        destination = self.root / 'extracted'
        with self.assertRaises(ValueError):
            extract_archive(archive, destination)
        self.assertFalse(destination.exists())

    def test_archive_escape_is_rejected_even_with_matching_fixture_hash(self):
        archive = self.root / 'escape.tar.gz'
        with tarfile.open(archive, 'w:gz') as bundle:
            member = tarfile.TarInfo('../escaped.txt')
            member.size = 3
            bundle.addfile(member, io.BytesIO(b'bad'))
        raw = archive.read_bytes()
        with self.assertRaises(ValueError):
            extract_archive(archive, self.root / 'extracted', len(raw), hashlib.sha256(raw).hexdigest())
        self.assertFalse((self.root / 'escaped.txt').exists())


if __name__ == '__main__':
    unittest.main()
