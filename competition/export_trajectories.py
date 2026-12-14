"""Export BioHaloRa agent sessions, sanitize, and archive (P3 helper).

Scans known agent session stores for files that mention this project, removes
credential-like strings, writes a manifest, and gzips the bundle. It never
uploads and never reads files outside the listed roots.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

MARKERS = ("biohalora", "halo-private", "halo-competition", "BioHaloRa")

SECRET_PATTERNS = [
    (re.compile(r"(hf_[A-Za-z0-9]{20,})"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"(sk-[A-Za-z0-9]{16,})"), "[REDACTED_API_KEY]"),
    (re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,})"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(?i)(authorization:\s*bearer\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[:=]\s*)['\"]?[^'\"\s]{8,}"), r"\1[REDACTED]"),
]

ROOTS = [
    Path.home() / ".claude" / "projects",
    Path.home() / ".codex" / "sessions",
    Path.home() / ".local" / "share" / "opencode",
]


def sanitize(text: str) -> str:
    for pattern, repl in SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "trajectories"
    bundle = out_dir / "biohalora-trajectories"
    bundle.mkdir(parents=True, exist_ok=True)
    manifest = []
    for root in ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not any(m in raw.lower() for m in MARKERS):
                continue
            cleaned = sanitize(raw)
            target = bundle / f"{path.parent.name}__{path.name}.txt"
            target.write_text(cleaned, encoding="utf-8")
            manifest.append(
                {
                    "source": str(path),
                    "export": target.name,
                    "sha256": hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
                    "bytes": target.stat().st_size,
                }
            )
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = out_dir / "biohalora-trajectories.tar.gz"
    with gzip.open(archive, "wb") as fh:
        import io
        import tarfile

        with tarfile.open(fileobj=fh, mode="w") as tar:
            tar.add(bundle, arcname="biohalora-trajectories")
    print(json.dumps({"files": len(manifest), "archive": str(archive), "bytes": archive.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
