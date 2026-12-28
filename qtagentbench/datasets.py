"""Frozen inputs and integrity checks shared by the challenge tracks."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
STEPS = "DSPREVO"
CAPTURE = json.loads((DATA / "recordings.json").read_text())
COMPARISON_PLAN = DATA / "model_comparison.json"
COMPARISON = json.loads(COMPARISON_PLAN.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recorded_manifest(folder):
    """Collection hashes describe the original run, not this narrower replay implementation."""
    path = folder / "manifest.json"
    if digest(path) != CAPTURE["manifests"][folder.name]:
        raise ValueError(f"Changed collection manifest: {folder.name}")
    return json.loads(path.read_text())
