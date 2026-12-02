"""Pinned BioHaloRa public model cache plans, provisioning and checksum verification."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from biohalora.infer import MODEL, REVISION

INVENTORY_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
INVENTORY_SOURCE = f"https://huggingface.co/api/models/{MODEL}/revision/{INVENTORY_REVISION}?blobs=true"
MAX_SNAPSHOT_BYTES = 20_000_000_000
TENSOR_BYTES = 8_045_591_552
INVENTORY = {
    ".gitattributes": (1570, "git-sha1", "52373fe24473b1aa44333d318f578ae6bf04b49b"),
    "LICENSE": (11343, "git-sha1", "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "README.md": (8168, "git-sha1", "b85879f8e465b5b02bd7ea13dd7ffaf22816bf59"),
    "config.json": (727, "git-sha1", "6988f134db143052042f2bd6e0c897bc6a605189"),
    "generation_config.json": (238, "git-sha1", "432531a002c181a19de338313d2375e9d7494d7e"),
    "merges.txt": (1671839, "git-sha1", "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "model-00001-of-00003.safetensors":
        (3957900840, "sha256", "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
    "model-00002-of-00003.safetensors":
        (3987450520, "sha256", "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
    "model-00003-of-00003.safetensors":
        (99630640, "sha256", "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
    "model.safetensors.index.json": (32819, "git-sha1", "4747b0297d3109f14db49886972e3369c9a00b2a"),
    "tokenizer.json": (11422654, "sha256", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9377, "git-sha1", "51c1be0d9192e7f6e6596de71d0f07d58fbc32ac"),
    "vocab.json": (2776833, "git-sha1", "4783fe10ac3adce15ac8f358ef5462739852c569"),
}


def _validate_inventory(inventory):
    for name, (size, algorithm, expected) in inventory.items():
        if not name or PurePosixPath(name).name != name or name in {".", ".."} or "\\" in name:
            raise ValueError("Cache inventory must contain flat safe filenames")
        if type(size) is not int or size <= 0 or algorithm not in {"sha256", "git-sha1"}:
            raise ValueError("Invalid inventory size or hash algorithm")
        length = 64 if algorithm == "sha256" else 40
        if len(expected) != length or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("Invalid inventory checksum")
    total = sum(entry[0] for entry in inventory.values())
    if not inventory or total > MAX_SNAPSHOT_BYTES:
        raise ValueError("Snapshot exceeds the 20 GB provisioning limit or is empty")
    return total


def build_plan(cache_root="/outputs/hf"):
    """Describe pinned cache files without network access, model imports or writes."""
    root = PurePosixPath(cache_root)
    if not root.is_absolute() or ".." in root.parts or PurePosixPath("/outputs") not in root.parents:
        raise ValueError("HF_HOME must be an absolute directory beneath the /outputs mount")
    if REVISION != INVENTORY_REVISION or MODEL != "Qwen/Qwen3-4B-Instruct-2507":
        raise ValueError("Inference model pin differs from the public cache inventory")
    total = _validate_inventory(INVENTORY)
    hub_cache = root / "hub"
    snapshot = hub_cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    return {
        "project": "BioHaloRa", "execution_state": "planned", "model": MODEL, "revision": REVISION,
        "hf_home": str(root), "hub_cache": str(hub_cache), "snapshot": str(snapshot),
        "inventory_source": INVENTORY_SOURCE, "inventory": INVENTORY,
        "snapshot_bytes": total, "maximum_snapshot_bytes": MAX_SNAPSHOT_BYTES,
        "requires": ["Explicit approval to execute this download command",
                     "Linux host with durable /outputs mounted and writable",
                     "Free /outputs capacity for remaining files plus 64 MiB",
                     "Free temporary disk capacity for the largest remaining file plus 64 MiB"],
    }


def _reject_symlink_chain(path):
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError(f"Cache path contains a symlink: {component}")


def verify_file(path, specification):
    """Require one regular file with its Hub-reported byte length and content hash."""
    path = Path(path)
    _reject_symlink_chain(path)
    size, algorithm, expected = specification
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing cache file or incorrect size: {path.name}")
    hasher = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
    if algorithm == "git-sha1":
        hasher.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    if hasher.hexdigest() != expected:
        raise ValueError(f"Cache checksum mismatch: {path.name}")


def verify_snapshot(snapshot, inventory=INVENTORY, tensor_bytes=TENSOR_BYTES):
    """Verify every regular file and complete safetensors index without loading weights."""
    total = _validate_inventory(inventory)
    snapshot = Path(snapshot)
    _reject_symlink_chain(snapshot)
    if not snapshot.is_dir() or {path.name for path in snapshot.iterdir()} != set(inventory):
        raise ValueError("Cache snapshot has missing or unexpected files")
    for name, specification in inventory.items():
        verify_file(snapshot / name, specification)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    mapping = index.get("weight_map")
    shards = {name for name in inventory if name.endswith(".safetensors")}
    if (not isinstance(mapping, dict) or not mapping or any(not isinstance(k, str) or not k for k in mapping)
            or set(mapping.values()) != shards or not shards
            or index.get("metadata", {}).get("total_size") != tensor_bytes):
        raise ValueError("Shard index differs from the complete pinned weight inventory")
    return {"project": "BioHaloRa", "execution_state": "verified", "model": MODEL,
            "revision": REVISION, "snapshot": str(snapshot), "verified_files": len(inventory),
            "snapshot_bytes": total, "tensor_bytes": tensor_bytes, "inventory_source": INVENTORY_SOURCE}


def _require_storage(plan):
    if platform.system() != "Linux" or not os.path.ismount("/outputs"):
        raise RuntimeError("Provisioning requires Linux and an actual durable mount at /outputs")
    snapshot = Path(plan["snapshot"])
    _reject_symlink_chain(snapshot)
    if not snapshot.resolve().is_relative_to(Path("/outputs").resolve()):
        raise ValueError("Resolved cache path escapes the /outputs mount")
    if snapshot.exists() and not snapshot.is_dir():
        raise ValueError("Cache snapshot path is not a directory")
    existing = {path.name for path in snapshot.iterdir()} if snapshot.exists() else set()
    if existing - INVENTORY.keys():
        raise ValueError("Existing snapshot has unexpected files")
    for name in existing:
        verify_file(snapshot / name, INVENTORY[name])
    missing = [name for name in INVENTORY if name not in existing]
    if missing:
        margin = 64 * 1024 * 1024
        if shutil.disk_usage("/outputs").free < sum(INVENTORY[name][0] for name in missing) + margin:
            raise RuntimeError("Insufficient free space on /outputs for the remaining pinned snapshot")
        if shutil.disk_usage(tempfile.gettempdir()).free < max(INVENTORY[name][0] for name in missing) + margin:
            raise RuntimeError("Insufficient temporary disk space for one model shard")
    return snapshot, missing


def _download_file(name, target, specification):
    expected_size = specification[0]
    request = Request(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
                      headers={"User-Agent": "BioHaloRa-cache/1"})
    received = 0
    with urlopen(request, timeout=60) as response, target.open("xb") as handle:
        if response.geturl().split(":", 1)[0] != "https":
            raise ValueError("Cache download redirected outside HTTPS")
        for block in iter(lambda: response.read(1024 * 1024), b""):
            received += len(block)
            if received > expected_size:
                raise ValueError(f"Download exceeds pinned byte limit: {name}")
            handle.write(block)
    verify_file(target, specification)


def provision(cache_root="/outputs/hf", execute=False):
    """Download only when explicitly executed; verify staging before durable regular-file copies."""
    plan = build_plan(cache_root)
    if not execute:
        return plan
    snapshot, missing = _require_storage(plan)
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in missing:
        with tempfile.TemporaryDirectory(prefix="biohalora-cache-") as temporary:
            staged = Path(temporary) / name
            _download_file(name, staged, INVENTORY[name])
            destination = snapshot / name
            with staged.open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            verify_file(destination, INVENTORY[name])
    return verify_snapshot(snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="/outputs/hf", help="HF_HOME beneath durable /outputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Download pinned public files only after approval")
    mode.add_argument("--verify", action="store_true", help="Read and checksum an existing cache; no downloads")
    args = parser.parse_args()
    if args.verify:
        result = verify_snapshot(build_plan(args.cache_root)["snapshot"])
    else:
        result = provision(args.cache_root, execute=args.execute)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
