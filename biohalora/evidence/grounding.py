"""Ground scientific assumptions/explanations to evidence identifiers; never override ground truth."""

import json
from pathlib import Path


def evidence_id(record):
    """Stable identifier for an evidence record (its content hash prefix)."""
    return "ev-" + record["content_sha256"][:16]


def build_index(corpus):
    """Map each evidence id to its record for citation lookup."""
    return {evidence_id(r): r for r in corpus.records()}


def ground(example, index):
    """Attach evidence ids to an example's assumptions by keyword overlap; never change its answer.

    Returns a new dict. Assumptions with no matching evidence are left ungrounded (empty list),
    which is honest: no evidence is invented. The deterministic expected answer is untouched.
    """
    assumptions = example.get("assumptions") or []
    grounded = []
    for assumption in assumptions:
        tokens = {t for t in _tokens(assumption) if len(t) > 3}
        matches = []
        for eid, record in index.items():
            haystack = " ".join([record["url"], *[e["text"] for e in record["excerpts"]]]).lower()
            if tokens and sum(1 for t in tokens if t in haystack) >= max(1, len(tokens) // 2):
                matches.append(eid)
        grounded.append({"assumption": assumption, "evidence_ids": sorted(set(matches))})
    result = dict(example)
    result["grounding"] = grounded
    return result


def _tokens(text):
    return "".join(c if c.isalnum() else " " for c in text.lower()).split()


def ground_file(example_path, corpus_path, output_path):
    """Ground every example in a training-only file; refuses to touch frozen eval files."""
    if "eval" in Path(example_path).name or "challenge" in Path(example_path).name:
        raise ValueError("Grounding never reads frozen evaluation files")
    corpus_records = [json.loads(line) for line in Path(corpus_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    index = {evidence_id(r): r for r in corpus_records}
    out = []
    for line in Path(example_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(ground(json.loads(line), index))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out), encoding="utf-8")
    return {"examples": len(out), "grounded_evidence": sum(len(g["evidence_ids"]) for r in out for g in r["grounding"])}
