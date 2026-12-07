"""Prepare commit-pinned private HF Jobs payloads; never submit or upload them."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from biohalora.conventions import BASE_COMMIT, verify_archive

COMMIT = "7de490def9614f7e8e313b1c1530712a48915f93"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILES = (
    "biohalora/__init__.py", "biohalora/validate_config.py",
    "biohalora/configs/sft_lora_phase2b.yaml", "biohalora/data/phase2b/train_sft.jsonl",
    "biohalora/cache.py", "biohalora/infer.py", "biohalora/verify.py", "biohalora/chemistry.py",
    "biohalora/conventions.py", "biohalora/training.py", "biohalora/telemetry.py",
)
PIPELINE_FILES = TRAIN_FILES + (
    "biohalora/pipeline.py", "biohalora/failure_analysis.py",
    "biohalora/configs/sft_lora_v2.yaml", "biohalora/data/phase2b/train_sft_v2.jsonl",
    "biohalora/evaluate.py", "biohalora/compare.py", "biohalora/experiment.py",
    "biohalora/data/eval.jsonl", "biohalora/data/eval_prompts.jsonl",
    "biohalora/data/phase2b/challenge.jsonl", "biohalora/data/phase2b/challenge_prompts.jsonl",
    "biohalora/data/phase2b/regression.jsonl", "biohalora/data/phase2b/regression_prompts.jsonl",
)
DIAGNOSE_FILES = TRAIN_FILES + ("biohalora/runtime_check.py",)
EVAL_FILES = (
    "biohalora/__init__.py", "biohalora/infer.py", "biohalora/verify.py", "biohalora/chemistry.py",
    "biohalora/evaluate.py", "biohalora/compare.py", "biohalora/experiment.py",
    "biohalora/data/eval.jsonl", "biohalora/data/eval_prompts.jsonl",
    "biohalora/data/phase2b/challenge.jsonl", "biohalora/data/phase2b/challenge_prompts.jsonl",
    "biohalora/data/phase2b/regression.jsonl", "biohalora/data/phase2b/regression_prompts.jsonl",
    "biohalora/cache.py", "biohalora/conventions.py",
)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def validate_source_commit(commit):
    """Reject commit identifiers other than a full lowercase Git SHA, without normalization."""
    if not isinstance(commit, str) or len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Source commit must be 40 lowercase hexadecimal characters")


def pinned(path, commit=COMMIT):
    validate_source_commit(commit)
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def validation_archive():
    """Export the untouched official source tree, with LF text, for the full convention suite."""
    return subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz", BASE_COMMIT], cwd=ROOT)


def prepare(output, kind, source_commit=None):
    """Export one exact commit when specified, otherwise the baseline plus identified local overlays."""
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new payload directory; previous exports must remain immutable")
    if kind not in {"train", "eval", "diagnose", "pipeline"}:
        raise ValueError("Payload kind must be train, eval or diagnose")
    if source_commit is not None:
        validate_source_commit(source_commit)
    source_files = {"train": TRAIN_FILES, "eval": EVAL_FILES, "diagnose": DIAGNOSE_FILES, "pipeline": PIPELINE_FILES}[kind]
    files, overrides = {}, {}
    for name in source_files:
        if source_commit is not None:
            original = content = pinned(name, source_commit)
        else:
            local_overlay = {"biohalora/cache.py", "biohalora/conventions.py",
                             "biohalora/runtime_check.py", "biohalora/training.py",
                             "biohalora/telemetry.py", "biohalora/pipeline.py",
                             "biohalora/evaluate.py", "biohalora/failure_analysis.py",
                             "biohalora/configs/sft_lora_v2.yaml",
                             "biohalora/data/phase2b/train_sft_v2.jsonl"}
            original = None if name in local_overlay else pinned(name)
            content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n") if name in local_overlay else original
        files["source/" + name] = content
        if content != original:
            overrides[name] = {"base_sha256": sha(original) if original is not None else None,
                               "payload_sha256": sha(content)}
    for name in ("data/manifest.json", "data/phase2b/manifest.json"):
        manifest = json.loads(pinned("biohalora/" + name))
        directory = "source/biohalora/" + str(Path(name).parent).replace("\\", "/") + "/"
        for filename, digest in manifest["sha256"].items():
            if directory + filename in files and sha(files[directory + filename]) != digest:
                raise ValueError("Pinned dataset disagrees with its frozen manifest")
    for target, source in (("payload.py", "biohalora/hf_jobs.py"), ("run.sh", "biohalora/hf_jobs_run.sh")):
        files[target] = (pinned(source, source_commit) if source_commit is not None
                         else (ROOT / source).read_bytes().replace(b"\r\n", b"\n"))
    if kind in {"train", "diagnose", "pipeline"}:
        files["validation/halo-base.tar.gz"] = validation_archive()
    manifest = {
        "project": "BioHaloRa", "source_commit": source_commit or COMMIT, "kind": kind, "image": IMAGE,
        "source_overrides": overrides,
        "validation_base_commit": BASE_COMMIT if kind in {"train", "diagnose", "pipeline"} else None,
        "preparation_helpers": ("All payload files, including payload.py and run.sh, are exported from source_commit"
                                if source_commit is not None else
                                "source_overrides, payload.py and run.sh are local Phase 3B remediation, identified by hash, not part of source_commit"),
        "files": {name: sha(content) for name, content in sorted(files.items())},
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    output.mkdir(parents=True)
    for name, content in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    if kind in {"train", "diagnose", "pipeline"}:
        verify_archive(output / "validation/halo-base.tar.gz")
    return sha(files["manifest.json"])


def verify(directory, expected_hash, kind, source_commit=COMMIT):
    """Reject changed, extra or misplaced payload files before loading training code."""
    validate_source_commit(source_commit)
    directory = Path(directory)
    data = (directory / "manifest.json").read_bytes()
    if sha(data) != expected_hash:
        raise ValueError("Payload manifest hash mismatch")
    manifest = json.loads(data)
    if manifest["source_commit"] != source_commit or manifest["kind"] != kind or manifest["image"] != IMAGE:
        raise ValueError("Wrong source commit, payload kind or image pin")
    expected = {"source/" + name for name in {"train": TRAIN_FILES, "eval": EVAL_FILES,
                                              "diagnose": DIAGNOSE_FILES, "pipeline": PIPELINE_FILES}[kind]} | {"payload.py", "run.sh"}
    if kind in {"train", "diagnose", "pipeline"}:
        if manifest.get("validation_base_commit") != BASE_COMMIT:
            raise ValueError("Wrong official validation base commit")
        expected.add("validation/halo-base.tar.gz")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if set(manifest["files"]) != expected or actual != expected | {"manifest.json"}:
        raise ValueError("Payload contains missing or unapproved files")
    for name, digest in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or sha(path.read_bytes()) != digest:
            raise ValueError("Changed or symlinked payload file: " + name)
    if kind in {"train", "diagnose", "pipeline"}:
        verify_archive(directory / "validation/halo-base.tar.gz")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--kind", choices=("train", "eval", "diagnose", "pipeline"), required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--source-commit", help="Full Git commit for exact export or expected verification pin")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.directory, args.kind, args.source_commit)
    else:
        verify(args.directory, args.manifest_sha256, args.kind, args.source_commit or COMMIT)
        result = "payload verified"
    sys.stdout.write(result + "\n")


if __name__ == "__main__":
    main()
