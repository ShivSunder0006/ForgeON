"""Run records: run.json describes a run, metrics.jsonl holds one JSON object per line."""

import dataclasses
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

from forgeon.config import config_hash, repo_root

PACKAGES = (
    "jax", "jaxlib", "libtpu", "flax", "optax", "orbax-checkpoint", "numpy", "huggingface-hub",
)  # fmt: skip


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def file_sha256(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def code_version() -> dict:
    """Commit of the code, and whether files differ from it. Unknown outside a repository."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repo_root(), capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _plain(value):
    """NaN and infinity are not JSON, but a diverged run must still be recorded."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


class Run:
    """Use as a context manager, so failed runs are recorded as failed."""

    def __init__(self, config, hardware: dict, data_files=(), root=None):
        digest = config_hash(config)
        self.id = f"{config.name}-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.folder = Path(root or repo_root() / "runs") / self.id
        self.folder.mkdir(parents=True)
        self.record = {
            "run_id": self.id,
            "status": "running",
            "started": now(),
            "finished": None,
            "config": dataclasses.asdict(config),
            "config_hash": digest,
            "seed": config.seed,
            "code": code_version(),
            "packages": package_versions(),
            "hardware": hardware,
            "data_sha256": {Path(p).name: file_sha256(p) for p in data_files},
        }
        self._save()

    def _save(self):
        text = json.dumps(_plain(self.record), indent=2, allow_nan=False)
        (self.folder / "run.json").write_text(text + "\n", encoding="utf-8")

    def log(self, **metrics):
        line = json.dumps(_plain({"time": now(), **metrics}), allow_nan=False)
        with open(self.folder / "metrics.jsonl", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        self.record["status"] = "failed" if kind else "finished"
        if kind:
            # Only the type: messages can contain paths or request details.
            self.record["error"] = kind.__name__
        self.record["finished"] = now()
        self._save()
