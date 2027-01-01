"""Input prompts, and result files that survive a disconnect."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

HUMANEVAL = Path(__file__).resolve().parent.parent / "data" / "HumanEval.jsonl.gz"
HUMANEVAL_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


def load_humaneval(path: Path = HUMANEVAL) -> list[dict]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HUMANEVAL_SHA256:
        raise ValueError(f"{path} is not the HumanEval file this pilot was designed for")
    return [json.loads(line) for line in gzip.decompress(raw).splitlines()]


def code_fingerprint() -> str:
    """Hash of every source file that affects the measurements, so one run never mixes versions."""
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "specdec").glob("*.py"))
    files += [root / "pilot" / f"{name}.py" for name in ("lora", "measure", "run", "store")]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode() + b"\0" + file.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


class ResultFile:
    """A JSON-lines file with one record per key. Finished keys are skipped on a rerun."""

    def __init__(self, path: Path, key_fields: tuple[str, ...]):
        self.path = Path(path)
        self.key_fields = key_fields
        self.records: dict[tuple, dict] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        good = 0
        data = self.path.read_bytes()
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break  # the process died while writing this line
            record = json.loads(line)
            self.records[self.key(record)] = record
            good += len(line)
        if good < len(data):
            with open(self.path, "r+b") as f:
                f.truncate(good)

    def key(self, record: dict) -> tuple:
        return tuple(record[k] for k in self.key_fields)

    def __contains__(self, key: tuple) -> bool:
        return key in self.records

    def add(self, *records: dict) -> None:
        text = "".join(json.dumps(r) + "\n" for r in records)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for r in records:
            self.records[self.key(r)] = r


def open_manifest(path: Path, settings: dict, resolve) -> dict:
    """Create the run's manifest, or check that an existing one has the same settings.

    `resolve()` runs only for a new run. It returns facts to freeze, such as model revisions.
    """
    path = Path(path)
    if path.exists():
        manifest = json.loads(path.read_text())
        changed = [k for k in settings if manifest["settings"].get(k) != settings[k]]
        if changed:
            raise ValueError(f"{path.parent} holds a run with different {changed}; use a new --out")
        return manifest
    manifest = {"settings": settings, **resolve()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(path)
    return manifest
