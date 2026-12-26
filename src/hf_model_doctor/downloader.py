"""Lightweight repo resolver: uses local dirs directly or downloads only small metadata/code files from HF Hub."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Iterator

ALLOW_PATTERNS = [
    "*.py",
    "*.json",
    "*.jinja",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "*.bpe",
    "*.vocab",
    "README.md",
    "readme.md",
    "*/*.py",
    "*/*.json",
    "*/*.jinja",
]

IGNORE_PATTERNS = [
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.gguf",
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.ckpt",
    "*.npz",
    "*.npy",
    "*.wav",
    "*.mp3",
    "*.mp4",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.webp",
    "*.tar*",
    "*.zip",
    "*.gz",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "model.safetensors.index.json",
]


@contextlib.contextmanager
def resolve_target(
    target: str,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> Iterator[tuple[Path, bool]]:
    """Yield (local_repo_dir, is_remote) for either a local directory or a Hugging Face repo ID."""
    candidate = Path(target).expanduser()
    if candidate.exists():
        if not candidate.is_dir():
            raise ValueError(f"Target path exists but is not a directory: {candidate}")
        yield candidate.resolve(), False
        return

    from huggingface_hub import snapshot_download

    effective_token = token or os.environ.get("HF_TOKEN") or None
    with tempfile.TemporaryDirectory(prefix="hf-model-doctor-") as tmpdir:
        local_dir = snapshot_download(
            repo_id=target,
            revision=revision,
            token=effective_token,
            local_dir=tmpdir,
            allow_patterns=ALLOW_PATTERNS,
            ignore_patterns=IGNORE_PATTERNS,
        )
        yield Path(local_dir).resolve(), True
