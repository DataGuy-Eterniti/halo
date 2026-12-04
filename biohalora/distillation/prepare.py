"""Export accepted teacher-derived supervision to Halo SFT format, separate from original data."""

import json
from pathlib import Path

ASSISTANT_TEMPLATE = "<|im_start|>assistant\n"


def _to_messages(prompt, response):
    """Render one accepted teacher row to the Halo SFT ``messages`` conversation schema."""
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": response}]}


def prepare(generated_path, output_path, min_accepted=True):
    """Keep only accepted teacher rows and write them as Halo SFT rows.

    Refuses to write over any frozen data path (contains 'train_sft', 'eval', 'challenge' or
    'regression' under the canonical data dir). Writes to a new teacher-specific file only.
    """
    output = Path(output_path)
    forbidden = ("train_sft", "eval", "challenge", "regression")
    if any(token in output.name for token in forbidden):
        raise ValueError("Teacher export must not target a frozen dataset filename")
    if output.exists():
        raise ValueError("Teacher export refuses to overwrite an existing dataset")
    rows = []
    seen = set()
    accepted = rejected = 0
    for line in Path(generated_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("verdict", {}).get("accepted"):
            rejected += 1
            continue
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        accepted += 1
        rows.append(_to_messages(row["prompt"], row["response"]))
    if min_accepted and not rows:
        raise ValueError("No accepted teacher rows to export")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return {"accepted": accepted, "rejected": rejected, "written": len(rows), "output": str(output)}
