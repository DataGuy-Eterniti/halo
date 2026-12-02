"""Cross-split family and normalized lexical overlap guards."""

import re


def normalized_question(prompt):
    """Remove output instructions, numeric substitutions and punctuation."""
    question = prompt.split(" Return", 1)[0]
    question = re.sub(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", " number ", question)
    return " ".join(re.findall(r"[a-z]+", question.lower()))


def _shingles(text):
    words = text.split()
    return set(zip(words, words[1:], words[2:], strict=False))


def audit_splits(splits, threshold=0.65):
    """Refuse duplicates and cross-split template/family or high lexical overlap.

    Numeric variants within a split are intentional. The lexical threshold is
    a screening rule, not a guarantee against every semantic paraphrase.
    """
    owners = {key: {} for key in ("id", "family", "template_id", "prompt", "normalized")}
    representatives = {}
    for split, rows in splits.items():
        local_ids, local_prompts = set(), set()
        for row in rows:
            if row["id"] in local_ids or row["prompt"] in local_prompts:
                raise ValueError(f"Duplicate row inside {split}: {row['id']}")
            local_ids.add(row["id"])
            local_prompts.add(row["prompt"])
            normalized = normalized_question(row["prompt"])
            for key, value in {**{k: row[k] for k in owners if k != "normalized"}, "normalized": normalized}.items():
                previous = owners[key].get(value)
                if previous is not None and previous != split:
                    raise ValueError(f"Cross-split {key} overlap: {previous}/{split}: {row['id']}")
                owners[key][value] = split
            representatives.setdefault((split, normalized), row["id"])
    templates = [(split, _shingles(text), row_id) for (split, text), row_id in representatives.items()]
    maximum = 0.0
    closest = None
    for index, (split, words, row_id) in enumerate(templates):
        for other_split, other_words, other_id in templates[index+1:]:
            if split == other_split:
                continue
            union = words | other_words
            score = len(words & other_words) / len(union) if union else 1.0
            if score > maximum:
                maximum, closest = score, [row_id, other_id]
            if score >= threshold:
                raise ValueError(f"Near-duplicate prompts ({score:.3f}): {row_id}/{other_id}")
    return {"threshold": threshold, "maximum_cross_split_similarity": maximum,
            "closest_pair": closest, "split_counts": {key: len(rows) for key, rows in splits.items()},
            "normalized_templates": len(templates)}
