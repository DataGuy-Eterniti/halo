"""Deduplicated evidence corpus: URL/DOI, timestamp, license, content hash, verified excerpts."""

import hashlib
import json
from pathlib import Path

REQUIRED = {"url", "retrieved_utc", "license", "content_sha256", "excerpts"}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_record(url, text, retrieved_utc, license_metadata, doi=None, excerpt_chars=600, max_excerpts=3):
    """Build one evidence record. Excerpts are bounded slices of the retrieved text, hashed."""
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("Evidence url must be an https URL")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Evidence text must be nonempty")
    clean = " ".join(text.split())
    excerpts = []
    step = max(excerpt_chars, 1)
    for start in range(0, min(len(clean), excerpt_chars * max_excerpts), step):
        chunk = clean[start:start + excerpt_chars]
        if chunk:
            excerpts.append({"text": chunk, "sha256": _sha(chunk)})
    return {"url": url, "doi": doi, "retrieved_utc": retrieved_utc,
            "license": license_metadata, "content_sha256": _sha(clean), "excerpts": excerpts}


def validate(record):
    """Reject records missing required fields or with inconsistent content hashes."""
    missing = REQUIRED - set(record)
    if missing:
        raise ValueError(f"Evidence record missing fields: {sorted(missing)}")
    for excerpt in record["excerpts"]:
        if _sha(" ".join(excerpt["text"].split())) != excerpt["sha256"]:
            raise ValueError("Excerpt hash does not match its text")
    return record


class Corpus:
    """Append-only, deduplicated evidence store keyed by content hash; refuses to overwrite."""

    def __init__(self, path):
        self.path = Path(path)
        self._records = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._records[record["content_sha256"]] = record

    def add(self, record):
        validate(record)
        self._records.setdefault(record["content_sha256"], record)
        return record["content_sha256"]

    def __len__(self):
        return len(self._records)

    def records(self):
        return list(self._records.values())

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in self._records.values())
        self.path.write_text(payload, encoding="utf-8")

    def by_url(self, url):
        return [r for r in self._records.values() if r["url"] == url]
