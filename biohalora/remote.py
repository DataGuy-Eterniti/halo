"""BioHaloRa H100/H200 execution plans; this module never launches a job."""

import argparse
import json
import shlex
from pathlib import PurePosixPath


def build_commands(scratch, hardware="H100", smoke=True):
    """Print reviewable commands for a pre-provisioned Linux Halo 1.3.0 host."""
    path = PurePosixPath(scratch)
    if not path.is_absolute() or ".." in path.parts or str(path) == "/":
        raise ValueError("Scratch must be an absolute persistent directory, not root")
    if path == PurePosixPath("/workspace") or PurePosixPath("/workspace") in path.parents:
        raise ValueError("Scratch must be outside the checkout mounted at /workspace")
    if hardware not in {"H100", "H200"}:
        raise ValueError("This Hopper plan supports H100 or H200")
    base = ["whitehalo", "shell", "--scratch", str(path), "--"]
    launch = ["whitehalo", "launch", "sft", "biohalora/configs/sft_lora_phase2b.yaml",
              "--scratch", str(path), "-n", "1", "--", "--report_to=none",
              "--output_dir=" + str(path / "biohalora" / ("smoke" if smoke else "sft"))]
    if smoke:
        launch.extend(["--max_steps=2", "--warmup_steps=0", "--save_strategy=no"])
    return {
        "project": "BioHaloRa", "hardware": hardware, "gpus": 1,
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "whitehalo_version": "1.3.0", "executes": False,
        "requirements": ["Run from checkout root on x86_64 Linux",
                         "Verify free scratch disk, RAM and GPU memory first",
                         "Provision pinned image and cached model separately with approval"],
        "commands": [shlex.join(base + ["python", "-m", "unittest", "discover",
                                        "-s", "biohalora/tests", "-v"]),
                     shlex.join(launch)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--hardware", choices=("H100", "H200"), default="H100")
    parser.add_argument("--train", action="store_true", help="Print a full training command")
    args = parser.parse_args()
    print(json.dumps(build_commands(args.scratch, args.hardware, not args.train), indent=2))


if __name__ == "__main__":
    main()
