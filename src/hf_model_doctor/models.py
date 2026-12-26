"""Core data models for hf-model-doctor."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass
class CheckFinding:
    check_id: str
    suite: str
    status: Status
    title: str
    message: str
    reproducer: str | None = None
    file: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "suite": self.suite,
            "status": self.status.value,
            "title": self.title,
            "message": self.message,
            "reproducer": self.reproducer,
            "file": self.file,
            "details": self.details,
        }


@dataclass
class CheckContext:
    target: str
    repo_dir: Path
    is_remote: bool
    revision: str | None = None
    trust_remote_code: bool = False
    token: str | None = None
    transformers_version: str = ""
    config_json: dict[str, Any] | None = None
    tokenizer_config_json: dict[str, Any] | None = None


@dataclass
class DoctorReport:
    target: str
    resolved_path: str
    transformers_version: str
    python_version: str
    trust_remote_code: bool
    duration_ms: int
    findings: list[CheckFinding] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        out = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
        for finding in self.findings:
            out[finding.status.value] = out.get(finding.status.value, 0) + 1
        return out

    def exit_code(self, fail_on: str = "error") -> int:
        if fail_on == "none":
            return 0
        if fail_on == "warning":
            return 1 if (self.counts["FAIL"] > 0 or self.counts["WARN"] > 0) else 0
        return 1 if self.counts["FAIL"] > 0 else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "resolved_path": self.resolved_path,
            "transformers_version": self.transformers_version,
            "python_version": self.python_version,
            "trust_remote_code": self.trust_remote_code,
            "duration_ms": self.duration_ms,
            "counts": self.counts,
            "findings": [f.to_dict() for f in self.findings],
        }
