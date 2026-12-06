"""BioHaloRa local-only inference plans and explicit GPU execution."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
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


def read_exemplars(path, count):
    """Read up to ``count`` (prompt, response) few-shot exemplars, validating shape."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = parse_json_object(line)
        except ValueError as exc:
            raise ValueError(f"Few-shot line {number} is invalid: {exc}") from exc
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"Few-shot line {number} lacks a nonempty prompt")
        if not isinstance(row.get("response"), str) or not row["response"].strip():
            raise ValueError(f"Few-shot line {number} lacks a nonempty response")
        rows.append({"prompt": row["prompt"], "response": row["response"]})
    if len(rows) < count:
        raise ValueError(f"Few-shot file must contain at least {count} exemplars")
    return rows[:count]


def _messages(prompt, exemplars):
    """Build the chat messages, injecting few-shot pairs before the real user turn."""
    messages = []
    for exemplar in exemplars or []:
        messages.append({"role": "user", "content": exemplar["prompt"]})
        messages.append({"role": "assistant", "content": exemplar["response"]})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_plan(prompts, output, model=MODEL, revision=REVISION, adapter=None,
               seed=20261202, max_new_tokens=128, temperature=0.7, allow_existing=False,
               exemplars=None):
    """Validate a local inference plan without importing model dependencies."""
    prompts, output = Path(prompts), Path(output)
    rows = read_prompts(prompts)
    if prompts.resolve() in {output.resolve(), output.with_suffix(".metadata.json").resolve()}:
        raise ValueError("Output cannot overwrite prompts")
    if not allow_existing and (output.exists() or output.with_suffix(".metadata.json").exists()):
        raise ValueError("Prediction artifacts already exist; use a new output path")
    if exemplars is not None and not isinstance(exemplars, list):
        raise ValueError("exemplars must be a list of prompt/response pairs")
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
        "few_shot": len(exemplars) if exemplars else 0, "exemplars": exemplars or [],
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
                _messages(row["prompt"], plan.get("exemplars")),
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
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in results)
    metadata = _provenance_metadata(
        plan, torch_version=torch.__version__, transformers_version=transformers.__version__,
        halo_version=halo_version, gpu=torch.cuda.get_device_name(0), batched=False,
        predictions_sha256=hashlib.sha256(payload.encode()).hexdigest())
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    with output.with_suffix(".metadata.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return metadata


def _provenance_metadata(plan, *, torch_version, transformers_version, halo_version, gpu,
                         batched, predictions_sha256=None):
    """One provenance shape for batched and resumable inference; compare reads every field."""
    return {
        **plan, "execution_state": "executed",
        "adapter_sha256": _directory_digest(plan["adapter"]) if plan["adapter"] else None,
        "checkpoint_sha256": _directory_digest(plan["model"]) if Path(plan["model"]).is_dir() else None,
        "torch_version": torch_version, "transformers_version": transformers_version,
        "peft_version": importlib.metadata.version("peft"),
        "halo_version": halo_version, "dtype": "bfloat16", "gpu": gpu, "attention": "sdpa",
        "batched": batched, "predictions_sha256": predictions_sha256,
    }


def _completed_ids(path):
    """Return the IDs already written to a partially complete predictions file, validating each line."""
    path = Path(path)
    if not path.exists():
        return set()
    done = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = parse_json_object(line)
        except ValueError as exc:
            raise ValueError(f"Resume file line {number} is corrupt: {exc}") from exc
        if set(row) != {"id", "response"} or row["id"] in done:
            raise ValueError(f"Resume file line {number} is not a unique id/response row")
        done.add(row["id"])
    return done


def execute_resumable(plan, batch_size=8):
    """Generate predictions in bounded batches, appending atomically so an interrupted run resumes.

    Already-written IDs are skipped; each batch is flushed and fsynced before the next. A JSONL
    sidecar ``<output>.progress.json`` records the last completed batch for observability.
    """
    rows = read_prompts(plan["prompts"])
    if hashlib.sha256(Path(plan["prompts"]).read_bytes()).hexdigest() != plan["dataset_sha256"]:
        raise ValueError("Prompt file changed after planning")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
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
    output = Path(plan["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    done = _completed_ids(output)
    todo = [row for row in rows if row["id"] not in done]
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
        model = peft.PeftModel.from_pretrained(model, plan["adapter"], local_files_only=True, is_trainable=False)
    model.eval()
    generation = dict(plan["generation"])
    if not generation["do_sample"]:
        generation.pop("temperature")
    progress = output.with_suffix(".progress.json")
    written = 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        with output.open("a", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
            for row in batch:
                transformers.set_seed(example_seed(plan["seed"], row["id"]))
                encoded = tokenizer.apply_chat_template(
                    _messages(row["prompt"], plan.get("exemplars")),
                    tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                ).to("cuda:0")
                if encoded["input_ids"].shape[-1] + generation["max_new_tokens"] > 4096:
                    raise ValueError("Prompt plus output exceeds the reviewed 4096-token budget")
                generated = model.generate(**encoded, **generation)
                answer = tokenizer.decode(generated[0, encoded["input_ids"].shape[-1]:], skip_special_tokens=True)
                stream.write(json.dumps({"id": row["id"], "response": answer}, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                written += 1
        progress.write_text(json.dumps({"completed": len(done) + written, "total": len(rows),
                                         "last_batch_start": start}, sort_keys=True) + "\n", encoding="utf-8")
    metadata = _provenance_metadata(
        plan, torch_version=torch.__version__, transformers_version=transformers.__version__,
        halo_version=halo_version, gpu=torch.cuda.get_device_name(0), batched=True,
        predictions_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {"completed": len(done) + written, "resumed": len(done), "written": written, "total": len(rows)}


def persist_directory(local, bucket_uri, dry_run=True):
    """Persist a checkpoint/adapter directory to an HF bucket with a checksum manifest.

    Writes a ``.persist-manifest.json`` (path -> sha256 -> bytes) locally, then syncs with
    ``hf buckets sync``. Refuses to run against a URI that is not an ``hf://buckets/`` target.
    This function only shells out when ``dry_run`` is False; callers gate real uploads on approval.
    """
    local = Path(local)
    if not local.is_dir():
        raise ValueError("Persist source must be an existing directory")
    if not str(bucket_uri).startswith("hf://buckets/"):
        raise ValueError("Persistence target must be an hf://buckets/ URI")
    files = {}
    for path in sorted(local.rglob("*")):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            files[path.relative_to(local).as_posix()] = {
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    manifest = {"project": "BioHaloRa", "source": str(local), "target": str(bucket_uri),
                "file_count": len(files), "files": files}
    (local / ".persist-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    command = ["hf", "buckets", "sync", str(local), str(bucket_uri)]
    if dry_run:
        return {"dry_run": True, "file_count": len(files), "command": command, "manifest": str(local / ".persist-manifest.json")}
    if shutil.which("hf") is None:
        raise RuntimeError("hf CLI is required to persist; pass dry_run=True to preview")
    subprocess.run(command, check=True)
    return {"dry_run": False, "file_count": len(files), "command": command}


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
    parser.add_argument("--resumable", action="store_true",
                        help="Append in batches and skip already-written IDs; safe to re-run")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--few-shot", type=int, default=0, help="Number of few-shot exemplars to prepend")
    parser.add_argument("--few-shot-file", type=Path, help="JSONL of prompt/response exemplars")
    args = parser.parse_args()
    exemplars = None
    if args.few_shot:
        if not args.few_shot_file:
            parser.error("--few-shot requires --few-shot-file")
        exemplars = read_exemplars(args.few_shot_file, args.few_shot)
    plan = build_plan(args.prompts, args.output, args.model, args.revision,
                      args.adapter, args.seed, args.max_new_tokens,
                      0.0 if args.greedy else args.temperature,
                      allow_existing=args.resumable and args.execute, exemplars=exemplars)
    if args.execute:
        result = execute_resumable(plan, args.batch_size) if args.resumable else execute(plan)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    else:
        sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
