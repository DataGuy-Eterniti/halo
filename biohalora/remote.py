"""BioHaloRa H100/H200 execution plans; this module never launches a job."""

import argparse
import json
import re
import shlex
import sys
from pathlib import PurePosixPath

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def build_commands(scratch, hardware="H100", smoke=True, run_name=None):
    """Print reviewable commands for a pre-provisioned Linux Halo 1.3.0 host."""
    path = PurePosixPath(scratch)
    if not path.is_absolute() or ".." in path.parts or str(path) == "/":
        raise ValueError("Scratch must be an absolute persistent directory, not root")
    if path == PurePosixPath("/workspace") or PurePosixPath("/workspace") in path.parents:
        raise ValueError("Scratch must be outside the checkout mounted at /workspace")
    if any(ord(char) < 32 for char in scratch) or scratch.startswith("//"):
        raise ValueError("Scratch must be a local Linux path without control characters")
    if path.parts[1] in {"tmp", "run", "dev", "proc", "sys"} or path == PurePosixPath("/var/tmp") or PurePosixPath("/var/tmp") in path.parents:
        raise ValueError("Scratch must use persistent storage, not a temporary or virtual filesystem")
    if hardware not in {"H100", "H200"}:
        raise ValueError("This Hopper plan supports H100 or H200")
    run_name = run_name or ("smoke" if smoke else "sft")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name) is None:
        raise ValueError("Run name must be a single safe path component")
    output = path / "biohalora" / run_name
    console_log = path / "biohalora" / (run_name + ".console.log")
    options = ["--scratch", str(path), "--image", IMAGE, "--gpus", "0",
               "--env-file", "none", "--env", "HF_HUB_OFFLINE=1",
               "--env", "HF_DATASETS_OFFLINE=1", "--env", "WANDB_MODE=disabled"]
    base = ["whitehalo", "shell", *options, "--"]
    launch = ["whitehalo", "launch", "sft", "biohalora/configs/sft_lora_phase2b.yaml",
              *options, "-n", "1", "--", "--report_to=none", "--output_dir=" + str(output)]
    if smoke:
        launch.extend(["--max_steps=2", "--warmup_steps=0", "--save_strategy=no"])
    return {
        "project": "BioHaloRa", "hardware": hardware, "gpus": 1,
        "image": IMAGE,
        "whitehalo_version": "1.3.0", "executes": False,
        "validation": "CLI/source contract only; remote hardware and mount persistence are unverified",
        "persistent_paths": {"output": str(output), "console_log": str(console_log),
                             "hf_cache": str(path / "hf"), "temporary_files": str(path / "tmp")},
        "requirements": ["Run from checkout root on x86_64 Linux",
                         "Verify free scratch disk, RAM and GPU memory first",
                         "Confirm resolved scratch is on durable storage and survives host termination",
                         "Provision pinned image and cached model separately with approval",
                         "Review preflight commands before separately approving any GPU execution"],
        "preflight_commands": [
            shlex.join(["python", "-c", "import importlib.metadata as m; assert m.version('whitehalo') == '1.3.0'"]),
            shlex.join(["readlink", "-f", str(path)]),
            shlex.join(["findmnt", "-T", str(path)]),
            shlex.join(["df", "-h", str(path)]), "free -h",
            "nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv",
            shlex.join(["whitehalo", "doctor", "--arch", "hopper", "--image", IMAGE,
                        "--scratch", str(path), "--env-file", "none"]),
        ],
        "commands": [shlex.join(base + ["python", "-m", "unittest", "discover",
                                        "-s", "biohalora/tests", "-v"]),
                     shlex.join(base + ["python", "-m", "biohalora.validate_config", "--phase", "2B",
                                       "--config", "biohalora/configs/sft_lora_phase2b.yaml", "--halo-schema"]),
                     "test ! -e " + shlex.quote(str(output)) + " && test ! -e " + shlex.quote(str(console_log))
                     + " && mkdir -p " + shlex.quote(str(output.parent)) + " && " + shlex.join(launch)
                     + " > " + shlex.quote(str(console_log)) + " 2>&1"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--hardware", choices=("H100", "H200"), default="H100")
    parser.add_argument("--train", action="store_true", help="Print a full training command")
    parser.add_argument("--run-name", help="Unique directory name under scratch/biohalora")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(build_commands(args.scratch, args.hardware, not args.train, args.run_name), indent=2) + "\n")


if __name__ == "__main__":
    main()
