"""BioHaloRa recipe checks; optional installed Halo dataclass schema inspection."""

import argparse
import ast
import dataclasses
import importlib
import json
import math
import re
import sys
import types
import typing
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "biohalora/configs/sft_lora.yaml"
# These upstream config fields are not declared in Halo's source.
# Their installed annotations are checked only by --halo-schema.
UPSTREAM_FIELDS = {"seed": int, "push_to_hub": bool, "save_strategy": str, "model_revision": str}

# BioHaloRa's narrow recipe contract, not a replacement for the Halo schema.
RECIPE_TYPES = {
    **dict.fromkeys(("model_name_or_path", "model_revision", "conversation_field", "assistant_message_template",
                     "lr_scheduler_type", "output_dir", "eval_strategy", "save_strategy", "report_to"), str),
    **dict.fromkeys(("train_on_completions_only", "use_peft", "bf16", "gradient_checkpointing", "packing",
                     "save_only_model", "logging_first_step", "push_to_hub"), bool),
    **dict.fromkeys(("lora_r", "lora_alpha", "per_device_train_batch_size", "per_device_eval_batch_size",
                     "gradient_accumulation_steps", "warmup_steps", "max_length", "save_total_limit",
                     "logging_steps", "dataloader_num_workers", "seed"), int),
    "num_train_epochs": float, "learning_rate": float, "dataset": list[str],
    "lora_target_modules": list[str], "gradient_checkpointing_kwargs": dict[str, bool], "test_size": type(None),
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate recipe key: {key}")
        result[key] = value
    return result


def read_config(path=DEFAULT_CONFIG):
    """Read the recipe's JSON subset of YAML without third-party dependencies."""
    with Path(path).open(encoding="utf-8") as stream:
        config = json.load(stream, object_pairs_hook=_unique_object)
    if not isinstance(config, dict):
        raise ValueError("BioHaloRa recipe must be a mapping")
    return config


def _local_fields(root):
    names = set()
    for relative in ("halo/configs/script_arguments.py", "halo/configs/sft.py"):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        names.update(node.target.id for node in ast.walk(tree)
                     if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name))
    for relative in ("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
                     "examples/sft/qwen3/qwen3-4b-ultrachat.yaml"):
        names.update(re.findall(r"^(\w+):", (root / relative).read_text(encoding="utf-8"), re.M))
    documentation = (root / "agent-docs/reference/configuration-reference.md").read_text(encoding="utf-8")
    section = documentation.split("### SFTConfig", 1)[1].split("### DPOConfig", 1)[0]
    names.update(re.findall(r"^\| `(\w+)`", section, re.M))
    return names


def _matches(value, annotation):
    origin = typing.get_origin(annotation)
    arguments = typing.get_args(annotation)
    if annotation is typing.Any:
        return True
    if origin in (typing.Union, types.UnionType):
        return any(_matches(value, member) for member in arguments)
    if origin is typing.Literal:
        return any(type(value) is type(choice) and value == choice for choice in arguments)
    if annotation is type(None):
        return value is None
    if annotation is float:
        return type(value) in (int, float) and math.isfinite(value)
    if annotation in (str, bool, int):
        return type(value) is annotation
    if origin is list or annotation is list:
        return type(value) is list and (not arguments or all(_matches(item, arguments[0]) for item in value))
    if origin is dict or annotation is dict:
        return type(value) is dict and (not arguments or all(
            _matches(key, arguments[0]) and _matches(item, arguments[1]) for key, item in value.items()))
    if isinstance(annotation, type):
        return isinstance(value, annotation)
    raise ValueError(f"Unsupported schema annotation: {annotation!r}")


def validate_config(config, root=ROOT, phase="2A"):
    """Check the project contract and local field evidence, not Halo runtime behavior."""
    if phase not in {"2A", "2B"}:
        raise ValueError("Unknown BioHaloRa recipe phase")
    unknown = set(config) - _local_fields(Path(root)) - UPSTREAM_FIELDS.keys()
    if unknown:
        raise ValueError(f"Fields absent from inspected SFT schema evidence: {sorted(unknown)}")
    if set(config) != set(RECIPE_TYPES):
        raise ValueError("BioHaloRa recipe must retain its explicit configuration fields")
    for key, annotation in RECIPE_TYPES.items():
        value = config[key]
        if not _matches(value, annotation):
            raise ValueError(f"Incorrect type for {key}: expected {annotation}")
        if annotation is float and value <= 0:
            raise ValueError(f"{key} must be positive")
        if type(value) is int and (value < 0 or (key not in {"seed", "warmup_steps", "dataloader_num_workers"} and value == 0)):
            raise ValueError(f"Invalid integer range for {key}")
    required = {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "model_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "dataset": ["biohalora/data/train_sft.jsonl" if phase == "2A" else "biohalora/data/phase2b/train_sft.jsonl"],
        "conversation_field": "messages", "test_size": None,
        "bf16": True, "use_peft": True, "train_on_completions_only": True,
        "eval_strategy": "no", "report_to": "none", "push_to_hub": False,
        "assistant_message_template": "<|im_start|>assistant\n",
    }
    for key, value in required.items():
        if config[key] != value:
            raise ValueError(f"BioHaloRa requires {key}={value!r}")
    if config["lora_r"] > 256 or config["max_length"] > 4096:
        raise ValueError("Recipe exceeds the reviewed small-model smoke-test bounds")
    if config["lora_target_modules"] != ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        raise ValueError("LoRA targets must match the official Qwen3 recipe")
    if config["gradient_checkpointing_kwargs"] != {"use_reentrant": False}:
        raise ValueError("Use the official non-reentrant checkpoint configuration")
    if (not config["output_dir"].startswith("/tmp/biohalora/")
            or ".." in PurePosixPath(config["output_dir"]).parts):
        raise ValueError("Outputs must be outside the checkout, under /tmp/biohalora/")
    if config["lr_scheduler_type"] != "cosine" or config["save_strategy"] != "epoch":
        raise ValueError("Keep the reviewed cosine schedule and epoch checkpoint strategy")
    return {"mode": "static", "fields": len(config),
            "upstream_fields_pending_installed_schema": sorted(UPSTREAM_FIELDS),
            "runtime_validated": False}


def validate_halo_schema(config):
    """Inspect installed annotations in the Halo image without constructing configs or models."""
    classes = (
        ("trl", "SFTConfig"), ("halo.configs.sft", "SFTScriptArguments"),
        ("halo.configs.script_arguments", "ModelArguments"),
        ("halo.configs.parallelism_arguments", "ParallelismArguments"),
    )
    declared = {}
    for module_name, name in classes:
        cls = getattr(importlib.import_module(module_name), name)
        annotations = typing.get_type_hints(cls)
        for field in dataclasses.fields(cls):
            if field.init:
                declared.setdefault(field.name, []).append(annotations[field.name])
    for key, value in config.items():
        if key not in declared or not all(_matches(value, annotation) for annotation in declared[key]):
            raise ValueError(f"Installed Halo schema rejects {key}={value!r}")
    return {"mode": "installed_halo_schema", "fields": len(config), "runtime_validated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--halo-schema", action="store_true", help="Run only inside pinned Halo 1.3.0 image")
    parser.add_argument("--phase", choices=("2A", "2B"), default="2A")
    args = parser.parse_args()
    config = read_config(args.config)
    report = validate_config(config, phase=args.phase)
    if args.halo_schema:
        report = validate_halo_schema(config)
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
