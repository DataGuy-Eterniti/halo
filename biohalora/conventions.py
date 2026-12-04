"""Pinned official Halo convention-suite extraction, collection and CPU execution."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

BASE_COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
BASE_TREE = "30998a9fbc83e650d57cc439b1cf35906b46f5b1"
ARCHIVE_BYTES = 24_861_131
ARCHIVE_SHA256 = "234871764071b95ac1cac7674771deaab1af3f7866cd2194358c836353e77f94"
TEST_MODULES = 74


def verify_archive(archive, expected_size=ARCHIVE_BYTES, expected_sha=ARCHIVE_SHA256):
    """Require the validation archive's pinned size and SHA-256 before use or upload."""
    raw = Path(archive).read_bytes()
    if len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Official Halo validation archive size or SHA-256 differs")


def extract_archive(archive, destination, expected_size=ARCHIVE_BYTES, expected_sha=ARCHIVE_SHA256):
    """Verify the exact official archive before extracting; reject escaping paths and links."""
    archive, destination = Path(archive), Path(destination)
    verify_archive(archive, expected_size, expected_sha)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        if any(PurePosixPath(m.name).is_absolute() or ".." in PurePosixPath(m.name).parts for m in members):
            raise ValueError("Validation archive contains an escaping member path")
        bundle.extractall(destination, members=members, filter="data")
    modules = sorted((destination / "tests/cpu/conventions").glob("test_*.py"))
    if len(modules) != TEST_MODULES:
        raise ValueError(f"Expected all {TEST_MODULES} official convention modules; found {len(modules)}")
    for name in ("tests/conftest.py", "tests/cpu/conftest.py", "tests/common/repo.py", "pyproject.toml"):
        if not (destination / name).is_file():
            raise ValueError("Validation archive lacks required test configuration or dependency")
    return len(modules)


GIT_IDENTITY = ("-c", "user.name=BioHaloRa Validation", "-c", "user.email=biohalora@invalid")


def initialize_checkout(root):
    """Turn the extracted tree into a real git checkout and require the official base tree."""
    root = Path(root)

    def git(*arguments, capture=False):
        command = ["git", "-C", str(root), *arguments]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"git {' '.join(arguments[1:])} failed: {result.stderr.strip()[:400]}")
        return result.stdout if capture else None

    git("init", "-q", "-b", "work")
    git("add", "-A")
    git(*GIT_IDENTITY, "commit", "-qm", "Official Halo base snapshot for convention validation")
    tree = git("rev-parse", "HEAD^{tree}", capture=True).strip()
    if tree != BASE_TREE:
        raise ValueError(f"Snapshot tree {tree} differs from the official base tree {BASE_TREE}")
    if git("status", "--porcelain", capture=True).strip():
        raise ValueError("Snapshot checkout is not clean")
    return tree


def collected_count(output):
    """Require pytest's successful collection summary to name a positive test count."""
    matches = re.findall(r"(?m)^\s*(\d+) tests? collected\b", output)
    if len(matches) != 1 or int(matches[0]) <= 0:
        raise ValueError("Pytest did not report a positive, unambiguous collected-test count")
    return int(matches[0])


def junit_counts(path):
    """Require executed non-skipped tests and no JUnit failures or errors; retain all skip counts."""
    report = junit_summary(path)
    if report["failures"] or report["errors"] or report["cases"] <= report["skipped"]:
        raise ValueError("Convention execution failed or executed no non-skipped test cases")
    return report


def junit_summary(path):
    """Non-raising JUnit tally for diagnostics: counts cases, failures, errors and skips."""
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    return {"cases": len(cases), "failures": len(list(root.iter("failure"))),
            "errors": len(list(root.iter("error"))), "skipped": len(list(root.iter("skipped")))}


def run_pytest(arguments, root, environment, log):
    """Write all subprocess output to a persistent log and propagate every unsuccessful exit."""
    with Path(log).open("w", encoding="utf-8") as handle:
        result = subprocess.run([sys.executable, "-m", "pytest", *arguments], cwd=root,
                                env=environment, stdout=handle, stderr=subprocess.STDOUT, check=False)
    output = Path(log).read_text(encoding="utf-8", errors="replace")
    sys.stdout.write(output[-8000:])
    sys.stdout.flush()
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args)
    return output


def run(archive, output_dir):
    """Collect and run the complete official suite in an isolated snapshot, preserving evidence outside it."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = ("conventions-collection.log", "conventions-collection.json", "conventions-tests.log",
               "conventions.xml", "conventions.json")
    if any((output_dir / name).exists() for name in records):
        raise ValueError("Convention evidence already exists; use a new run directory")
    with tempfile.TemporaryDirectory(prefix="biohalora-validation-") as temporary:
        root = Path(temporary)
        modules = extract_archive(archive, root)
        tree = initialize_checkout(root)
        # Official CI runs the suite with Hub access for small public roster/tokenizer
        # fixtures; keep implicit tokens off so only public models can resolve.
        environment = dict(os.environ, PYTHONPATH=str(root), HF_HUB_OFFLINE="0", HF_DATASETS_OFFLINE="0",
                           HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONDONTWRITEBYTECODE="1")
        arguments = ["-c", str(root / "pyproject.toml"), "-m", "cpu", str(root / "tests/cpu/conventions")]
        collection = run_pytest([*arguments, "--collect-only", "-q"], root, environment,
                                output_dir / records[0])
        count = collected_count(collection)
        evidence = {"official_base_commit": BASE_COMMIT, "official_base_tree": BASE_TREE,
                    "snapshot_tree": tree, "archive_sha256": ARCHIVE_SHA256,
                    "test_modules": modules, "collected_tests": count,
                    "scope": "Unmodified official base source as a git checkout, official CI "
                             "environment (public Hub fixtures, no implicit tokens)"}
        (output_dir / records[1]).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        run_pytest([*arguments, "--junitxml=" + str(output_dir / records[3])], root, environment,
                   output_dir / records[2])
        evidence.update(junit_counts(output_dir / records[3]))
        evidence["status"] = "passed"
        (output_dir / records[4]).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence


def diagnose(archive, output_dir, node_id):
    """Run one official test node in the untouched snapshot; record pass or the exact failure, no exit on failure."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = ("diagnostic-collection.log", "diagnostic-tests.log", "diagnostic.xml", "diagnostic.json")
    if any((output_dir / name).exists() for name in records):
        raise ValueError("Diagnostic evidence already exists; use a new run directory")
    with tempfile.TemporaryDirectory(prefix="biohalora-diagnostic-") as temporary:
        root = Path(temporary)
        modules = extract_archive(archive, root)
        tree = initialize_checkout(root)
        environment = dict(os.environ, PYTHONPATH=str(root), HF_HUB_OFFLINE="0", HF_DATASETS_OFFLINE="0",
                           HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONDONTWRITEBYTECODE="1")
        base = ["-c", str(root / "pyproject.toml"), "-m", "cpu", str(root / "tests/cpu/conventions")]
        run_pytest([*base, "--collect-only", "-q"], root, environment, output_dir / records[0])
        result = subprocess.run([sys.executable, "-m", "pytest", *base, node_id,
                                 "--junitxml=" + str(output_dir / records[2]), "-q"],
                                cwd=root, env=environment, capture_output=True, text=True, check=False)
        (output_dir / records[1]).write_text(result.stdout + result.stderr, encoding="utf-8")
        sys.stdout.write((result.stdout + result.stderr)[-8000:])
        sys.stdout.flush()
        report = {"official_base_commit": BASE_COMMIT, "official_base_tree": BASE_TREE,
                  "snapshot_tree": tree, "archive_sha256": ARCHIVE_SHA256, "test_modules": modules,
                  "node_id": node_id, "exit_code": result.returncode, "scope": "single official test node, "
                  "untouched snapshot, original tolerances; not a full-suite run"}
        if (output_dir / records[2]).exists():
            broken = junit_summary(output_dir / records[2])
            report.update(broken)
        report["status"] = "passed" if result.returncode == 0 else "failed"
        (output_dir / records[3]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--node-id", help="run only this official test node as a diagnostic instead of the suite")
    args = parser.parse_args()
    try:
        report = (diagnose(args.archive, args.output_dir, args.node_id) if args.node_id
                  else run(args.archive, args.output_dir))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
