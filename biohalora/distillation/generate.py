"""Asynchronous, resumable teacher generation with bounded concurrency and provenance."""

import asyncio
import hashlib
import json
import os
from pathlib import Path

from biohalora.distillation import providers
from biohalora.distillation.validate import validate_response

SYSTEM_PROMPT = (
    "You are a careful biochemistry tutor. Solve the problem with explicit steps. "
    "Return exactly one JSON object and no prose: {\"value\": <number>, \"unit\": <unit>} "
    "for numeric answers, or {\"status\": \"invalid\", \"reason\": <code>} when the stated "
    "assumptions make the requested calculation invalid. Never guess.")


def _example_key(example):
    return example.get("id") or hashlib.sha256(example["prompt"].encode()).hexdigest()


def _done(path):
    if not Path(path).exists():
        return set()
    return {json.loads(line)["id"] for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}


async def generate_one(config, model, example, temperature, max_tokens, timeout):
    """Query one teacher example, retrying nothing (single attempt); return a provenance record."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": example["prompt"]}]
    content = await asyncio.to_thread(providers.chat, config, model, messages, temperature, max_tokens, timeout)
    verdict = validate_response(example, content)
    return {"id": _example_key(example), "prompt": example["prompt"], "response": content,
            "teacher": {"provider": config["provider"], "model": model, "temperature": temperature,
                        "max_tokens": max_tokens},
            "verdict": verdict}


async def generate_many(examples, provider, model, output, temperature=0.2, max_tokens=1024,
                        concurrency=4, timeout=60.0, progress=None):
    """Generate teacher responses for all not-yet-done examples, appending accepted/rejected rows.

    Rows are appended and fsynced as they complete so an interrupted run resumes by skipping
    completed ids. Rejected rows are still written (with the verdict) for provenance; downstream
    prepare.py keeps only accepted ones.
    """
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    config = providers.provider_config(provider)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = _done(output)
    todo = [e for e in examples if _example_key(e) not in done]
    semaphore = asyncio.Semaphore(concurrency)

    async def one(example):
        async with semaphore:
            row = await generate_one(config, model, example, temperature, max_tokens, timeout)
        with output.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if progress is not None:
            progress.append(row["id"])
        return row

    rows = await asyncio.gather(*(one(e) for e in todo))
    return {"generated": len(rows), "skipped": len(done), "total": len(examples),
            "accepted": sum(r["verdict"]["accepted"] for r in rows)}
