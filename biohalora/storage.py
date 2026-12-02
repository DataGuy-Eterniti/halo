"""BioHaloRa private Bucket checks and small independent persistence probes."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from biohalora.cache import INVENTORY, REVISION

BUCKETS = ("biohalora-train-inputs", "biohalora-eval-inputs", "biohalora-runs")
PROBE = b'{"project":"BioHaloRa","purpose":"private persistence probe","version":1}\n'


def verify_private_buckets(api, namespace):
    """Require exact personal namespace and private visibility for every planned bucket."""
    if namespace != "Eterniti":
        raise ValueError("This reviewed plan requires the Eterniti namespace")
    for name in BUCKETS:
        info = api.bucket_info(f"{namespace}/{name}")
        if info.id != f"{namespace}/{name}" or info.private is not True:
            raise ValueError("Wrong bucket owner/name or public visibility")


def write_probe(directory):
    """Prepare one small local probe for a separately approved private upload."""
    directory = Path(directory)
    target = directory / "probe.json"
    if target.exists() and target.read_bytes() != PROBE:
        raise ValueError("Refusing to overwrite a different probe")
    directory.mkdir(parents=True, exist_ok=True)
    target.write_bytes(PROBE)
    return hashlib.sha256(PROBE).hexdigest()


def verify_probe(api, namespace, remote_path="preflight-001/probe.json"):
    """Read only the known small probe through the remote API, never through a mount cache."""
    verify_private_buckets(api, namespace)
    if remote_path != "preflight-001/probe.json":
        raise ValueError("Only the reviewed probe path may be downloaded locally")
    bucket = f"{namespace}/biohalora-runs"
    entries = list(api.get_bucket_paths_info(bucket, [remote_path]))
    if len(entries) != 1 or entries[0].path != remote_path or entries[0].size != len(PROBE):
        raise ValueError("Remote probe missing, duplicated or wrong size")
    with tempfile.TemporaryDirectory(prefix="biohalora-probe-") as temporary:
        target = Path(temporary) / "probe.json"
        api.download_bucket_files(bucket, [(entries[0], target)], raise_on_missing_files=True)
        if target.read_bytes() != PROBE:
            raise ValueError("Independent remote probe read-back differs")
    return {"project": "BioHaloRa", "remote_probe_verified": True,
            "sha256": hashlib.sha256(PROBE).hexdigest(),
            "scope": "Private bucket API persistence for the probe only; not checkpoint durability"}


def verify_run(api, namespace, run, manifest_path, stage):
    """Independently read bounded, mount-written completion records; never fetch weights."""
    verify_private_buckets(api, namespace)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run):
        raise ValueError("Unsafe run identifier")
    record = {"provision": "cache-provision.json", "preflight": "preflight-passed.json",
              "smoke": "completed.txt"}.get(stage)
    if record is None:
        raise ValueError("Unsupported persistence verification stage")
    names = ("exit-code.txt", "input-manifest.json", "console.log", record)
    paths = {f"runs/{run}/{name}" for name in names}
    bucket = f"{namespace}/biohalora-runs"
    entries = list(api.get_bucket_paths_info(bucket, sorted(paths)))
    if (len(entries) != len(paths) or {entry.path for entry in entries} != paths
            or any(not 0 < entry.size <= 4_000_000 for entry in entries)):
        raise ValueError("Remote run records missing, empty or above the small-file limit")
    with tempfile.TemporaryDirectory(prefix="biohalora-readback-") as temporary:
        root = Path(temporary)
        api.download_bucket_files(bucket, [(entry, root / Path(entry.path).name) for entry in entries],
                                  raise_on_missing_files=True)
        expected = Path(manifest_path).read_bytes()
        if ((root / "exit-code.txt").read_text().strip() != "0"
                or (root / "input-manifest.json").read_bytes() != expected):
            raise ValueError("Failed run or unexpected persisted input manifest")
        content = (root / record).read_bytes()
        if stage == "preflight" and content != expected:
            raise ValueError("Persisted preflight did not verify this payload")
        if stage == "smoke" and content.strip() != b"completed":
            raise ValueError("Smoke completion marker invalid")
        if stage == "provision":
            report = json.loads(content)
            if (report.get("execution_state") != "verified" or report.get("revision") != REVISION
                    or report.get("verified_files") != len(INVENTORY)):
                raise ValueError("Cache provisioning did not complete")
        hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
    return {"project": "BioHaloRa", "run": run, "remote_records_verified": hashes,
            "scope": "Independent API readback of closed job records; cache requires fresh-mount verification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-probe", "check-private", "verify-probe", "verify-run"))
    parser.add_argument("--directory", type=Path, default=Path("biohalora/outputs/hf_jobs/storage-probe"))
    parser.add_argument("--namespace", default="Eterniti")
    parser.add_argument("--run")
    parser.add_argument("--stage", choices=("provision", "preflight", "smoke"))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.action == "prepare-probe":
        result = {"sha256": write_probe(args.directory)}
    elif args.action == "check-private":
        verify_private_buckets(HfApi(), args.namespace)
        result = {"all_three_buckets_private": True}
    elif args.action == "verify-probe":
        result = verify_probe(HfApi(), args.namespace)
    else:
        if not all((args.run, args.stage, args.manifest)):
            parser.error("verify-run requires --run, --stage and --manifest")
        result = verify_run(HfApi(), args.namespace, args.run, args.manifest, args.stage)
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
