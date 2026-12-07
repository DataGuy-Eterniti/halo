"""Bounded, resumable teacher pilot with independent validation and provenance."""

import argparse
import asyncio
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

from biohalora.distillation import providers
from biohalora.distillation.validate import validate_response

SYSTEM_PROMPT = (
    "You are a careful biochemistry tutor. Solve the problem with explicit equations, "
    "substitutions, units and assumptions. Return exactly one JSON object and no prose: "
    "{\"value\": <number>, \"unit\": <unit>} for numeric answers, or "
    "{\"status\": \"invalid\", \"reason\": <code>} when the stated assumptions make the "
    "requested calculation invalid or underdetermined. Never guess.")


def sample_examples(rows, limit=100, seed=20261209):
    """Round-robin across domains for a bounded, deterministic pilot."""
    rng = random.Random(seed)
    by_domain = {}
    for row in rows:
        by_domain.setdefault(row.get("domain", "unknown"), []).append(row)
    for values in by_domain.values():
        rng.shuffle(values)
    ordered = []
    while len(ordered) < min(limit, len(rows)):
        progressed = False
        for domain in sorted(by_domain):
            if by_domain[domain] and len(ordered) < limit:
                ordered.append(by_domain[domain].pop())
                progressed = True
        if not progressed:
            break
    return ordered


def _done(path):
    path = Path(path)
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


async def run_pilot(examples, provider, model, output, summary_path, *, concurrency=4,
                    temperature=0.2, max_tokens=768, timeout=60.0):
    config = providers.provider_config(provider)
    output, summary_path = Path(output), Path(summary_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = _done(output)
    todo = [row for row in examples if row["id"] not in done]
    semaphore = asyncio.Semaphore(concurrency)
    usage = Counter()
    reasons = Counter()
    domains = Counter()
    accepted = 0

    async def one(example):
        nonlocal accepted
        async with semaphore:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": example["prompt"]}]
            result = await asyncio.to_thread(providers.chat_with_usage, config, model, messages,
                                             temperature, max_tokens, timeout)
        verdict = validate_response(example, result["content"])
        row = {"id": example["id"], "domain": example.get("domain"), "family": example.get("family"),
               "teacher": {"provider": provider, "model": result["model"], "usage": result["usage"],
                           "response_id": result.get("response_id"), "temperature": temperature,
                           "max_tokens": max_tokens},
               "response": result["content"], "verdict": verdict,
               "provenance": "teacher output independently validated by biohalora.reference"}
        with output.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        usage.update({key: int(value) for key, value in result["usage"].items()
                      if isinstance(value, int)})
        reasons[verdict["reason"]] += 1
        domains[example.get("domain", "unknown")] += 1
        accepted += int(bool(verdict["accepted"]))
        return row

    await asyncio.gather(*(one(row) for row in todo))
    summary = {"project": "BioHaloRa", "provider": provider, "model": model,
               "total": len(examples), "generated": len(todo), "skipped": len(done),
               "accepted": accepted, "rejected": len(todo) - accepted,
               "acceptance_rate": (accepted / len(todo)) if todo else None,
               "rejection_reasons": dict(reasons), "domains": dict(domains),
               "token_usage": dict(usage), "cost_usd": None,
               "cost_basis": "token usage recorded; provider price not assumed"}
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--provider", choices=sorted(providers.PROVIDERS), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = sample_examples(rows, args.limit)
    summary = asyncio.run(run_pilot(examples, args.provider, args.model, args.output,
                                    args.summary, concurrency=args.concurrency,
                                    max_tokens=args.max_tokens, timeout=args.timeout))
    sys.stdout.write(json.dumps({k: summary[k] for k in
                                ("total", "generated", "accepted", "rejected",
                                 "acceptance_rate", "token_usage")}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
