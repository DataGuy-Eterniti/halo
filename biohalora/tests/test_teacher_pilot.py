"""Bounded teacher-pilot contract tests; no network calls."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biohalora.distillation import pilot

ROOT = Path(__file__).resolve().parents[2]


def _row():
    return json.loads((ROOT / "biohalora/data/phase2b/train.jsonl").read_text(encoding="utf-8").splitlines()[0])


def test_pilot_accepts_correct_and_rejects_malformed_without_network():
    good = _row()
    bad = dict(good, id=good["id"] + "-bad", prompt=good["prompt"] + " (variant)")
    with TemporaryDirectory() as temp:
        output, summary_path = Path(temp) / "pilot.jsonl", Path(temp) / "summary.json"

        def fake(config, model, messages, temperature, max_tokens, timeout):
            content = json.dumps(good["expected"]) if messages[-1]["content"] == good["prompt"] else "not json"
            return {"content": content, "usage": {"total_tokens": 10}, "model": model,
                    "provider": "nebius", "response_id": "test"}

        with patch.object(pilot.providers, "provider_config", return_value={}), \
                patch.object(pilot.providers, "chat_with_usage", side_effect=fake):
            summary = asyncio.run(pilot.run_pilot(
                [good, bad], "nebius", "test-model", output, summary_path, concurrency=1))
        assert summary["accepted"] == 1
        assert summary["rejected"] == 1
        assert summary["token_usage"]["total_tokens"] == 20
        assert summary["rejection_reasons"]["malformed_json"] == 1
        assert len(output.read_text(encoding="utf-8").splitlines()) == 2


def test_sample_examples_is_deterministic_and_domain_balanced():
    rows = [{"id": f"x{i}", "domain": d, "prompt": "p"} for i, d in enumerate(["a", "b", "a", "b", "a", "b"])]
    first = pilot.sample_examples(rows, limit=4, seed=1)
    second = pilot.sample_examples(rows, limit=4, seed=1)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert {row["domain"] for row in first} == {"a", "b"}
