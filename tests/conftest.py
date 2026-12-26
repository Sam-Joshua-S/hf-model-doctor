"""Shared pytest fixtures for hf-model-doctor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hf_model_doctor.models import CheckContext


@pytest.fixture
def make_repo(tmp_path: Path):
    """Factory that creates a local fake HF repo directory with arbitrary files."""
    def _factory(files: dict[str, str | dict[str, Any]], name: str = "repo") -> Path:
        repo = tmp_path / name
        repo.mkdir(parents=True, exist_ok=True)
        for rel, content in files.items():
            dest = repo / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, dict):
                dest.write_text(json.dumps(content, indent=2), encoding="utf-8")
            else:
                dest.write_text(content, encoding="utf-8")
        return repo

    return _factory


def make_ctx(repo_dir: Path, *, trust_remote_code: bool = True, transformers_version: str = "5.0.0") -> CheckContext:
    cfg = None
    cfg_path = repo_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = None
    return CheckContext(
        target=str(repo_dir),
        repo_dir=repo_dir,
        is_remote=False,
        trust_remote_code=trust_remote_code,
        transformers_version=transformers_version,
        config_json=cfg,
    )
