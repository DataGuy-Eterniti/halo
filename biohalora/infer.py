"""BioHaloRa local-only inference plans and explicit GPU execution."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path

from biohalora.verify import parse_json_object

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read_prompts(path):
    """Read inference-only records; gold fields and duplicate identifiers raise."""
    rows = []
    seen = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = parse_json_object(line)
        if set(row) != {"id", "prompt"}:
            raise ValueError("Inference accepts exactly id and prompt; never reference answers")
        if any(not isinstance(row[key], str) or not row[key].strip() for key in row):
            raise ValueError("Prompt and ID must be nonempty strings")
        if row["id"] in seen:
            raise ValueError("Duplicate prompt ID")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Prompt file is empty")
    return rows


def example_seed(seed, example_id):
    """Derive order-independent generation randomness for paired model runs."""
    digest = hashlib.sha256(f"{seed}:{example_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def build_plan(prompts, output, model=MODEL, revision=REVISION, adapter=None,
               seed=20261202, max_new_tokens=128, temperature=0.7):
    """Validate a local inference plan without importing model dependencies."""
    prompts, output = Path(prompts), Path(output)
    rows = read_prompts(prompts)
    if prompts.resolve() in {output.resolve(), output.with_suffix(".metadata.json").resolve()}:
        raise ValueError("Output cannot overwrite prompts")
    if output.exists() or output.with_suffix(".metadata.json").exists():
        raise ValueError("Prediction artifacts already exist; use a new output path")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
        raise ValueError("max_new_tokens must be between 1 and 4096")
    if (type(temperature) not in (int, float) or not math.isfinite(temperature)
            or temperature < 0 or temperature > 2):
        raise ValueError("Temperature must be finite and between 0 and 2")
    if model != MODEL and not Path(model).is_dir():
        raise ValueError("Use the pinned base model or a local full checkpoint directory")
    if model == MODEL and revision != REVISION:
        raise ValueError("The base model must use the reviewed pinned revision")
    if adapter is not None and not Path(adapter).is_dir():
        raise ValueError("Adapter must be an existing local directory")
    return {
        "project": "BioHaloRa", "framework": "Halo 1.3.0", "model": str(model),
        "execution_state": "planned",
        "revision": revision, "tokenizer_revision": REVISION,
        "adapter": str(adapter) if adapter is not None else None, "seed": seed,
        "prompts": str(prompts), "output": str(output), "count": len(rows),
        "dataset_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "generation": {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0,
                       "temperature": temperature, "top_p": 1.0, "top_k": 0,
                       "repetition_penalty": 1.0},
        "per_example_seed": "sha256(seed:id)", "local_files_only": True,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _directory_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError("Checkpoint fingerprints refuse symlinked files")
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def execute(plan):
    """Run explicit single-GPU inference inside Halo using already-cached weights."""
    rows = read_prompts(plan["prompts"])
    if hashlib.sha256(Path(plan["prompts"]).read_bytes()).hexdigest() != plan["dataset_sha256"]:
        raise ValueError("Prompt file changed after planning")
    halo_version = importlib.metadata.version("halo")
    if halo_version != "1.3.0":
        raise RuntimeError(f"BioHaloRa requires Halo 1.3.0, found {halo_version}")
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    finalization = importlib.import_module("halo.model_loading.finalization")
    precision = importlib.import_module("halo.model_loading.dtype")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU execution requires an approved Halo CUDA environment")
    precision.configure_float32_matmul_precision()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        plan["model"], revision=plan["revision"], local_files_only=True,
        trust_remote_code=False, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    finalization.finalize_loaded_model(model)
    if plan["adapter"]:
        peft = importlib.import_module("peft")
        model = peft.PeftModel.from_pretrained(
            model, plan["adapter"], local_files_only=True, is_trainable=False,
        )
    model.eval()
    generation = dict(plan["generation"])
    if not generation["do_sample"]:
        generation.pop("temperature")
    results = []
    with torch.inference_mode():
        for row in rows:
            transformers.set_seed(example_seed(plan["seed"], row["id"]))
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt",
                return_dict=True,
            ).to("cuda:0")
            if encoded["input_ids"].shape[-1] + generation["max_new_tokens"] > 4096:
                raise ValueError("Prompt plus output exceeds the reviewed 4096-token budget")
            generated = model.generate(**encoded, **generation)
            answer = tokenizer.decode(
                generated[0, encoded["input_ids"].shape[-1]:], skip_special_tokens=True,
            )
            results.append({"id": row["id"], "response": answer})
    output = Path(plan["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        **plan, "execution_state": "executed",
        "adapter_sha256": _directory_digest(plan["adapter"]) if plan["adapter"] else None,
        "checkpoint_sha256": _directory_digest(plan["model"]) if Path(plan["model"]).is_dir() else None,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "peft_version": importlib.metadata.version("peft"),
        "halo_version": halo_version, "dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(0), "attention": "sdpa",
    }
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in results)
    metadata["predictions_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    with output.with_suffix(".metadata.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--greedy", action="store_true", help="Disable sampling; seed repeats then test stability")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = build_plan(args.prompts, args.output, args.model, args.revision,
                      args.adapter, args.seed, args.max_new_tokens,
                      0.0 if args.greedy else args.temperature)
    sys.stdout.write(json.dumps(execute(plan) if args.execute else plan, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
