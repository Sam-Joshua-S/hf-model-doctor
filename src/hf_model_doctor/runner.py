"""Orchestrates target resolution and execution of selected check suites."""

from __future__ import annotations

import json
import platform
import time
from typing import Sequence

import transformers

from hf_model_doctor.checks import CHECK_SUITES
from hf_model_doctor.downloader import resolve_target
from hf_model_doctor.models import CheckContext, CheckFinding, DoctorReport, Status


def parse_checks(checks_arg: str | Sequence[str] | None) -> list[str]:
    if not checks_arg or checks_arg == "all":
        return list(CHECK_SUITES.keys())
    if isinstance(checks_arg, str):
        names = [c.strip() for c in checks_arg.split(",") if c.strip()]
    else:
        names = [c.strip() for c in checks_arg if c.strip()]
    if "all" in names:
        return list(CHECK_SUITES.keys())
    unknown = [n for n in names if n not in CHECK_SUITES]
    if unknown:
        valid = ", ".join(CHECK_SUITES.keys())
        raise ValueError(f"Unknown check suite(s): {', '.join(unknown)}. Valid suites: {valid}")
    return names


def run_checks(
    target: str,
    *,
    checks: str | Sequence[str] = "all",
    trust_remote_code: bool = False,
    revision: str | None = None,
    token: str | None = None,
) -> DoctorReport:
    selected = parse_checks(checks)
    t0 = time.perf_counter()

    with resolve_target(target, revision=revision, token=token) as (repo_dir, is_remote):
        config_json = None
        tok_cfg_json = None
        cfg_path = repo_dir / "config.json"
        if cfg_path.exists():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    config_json = loaded
            except Exception:
                pass
        tok_path = repo_dir / "tokenizer_config.json"
        if tok_path.exists():
            try:
                loaded = json.loads(tok_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    tok_cfg_json = loaded
            except Exception:
                pass

        ctx = CheckContext(
            target=target,
            repo_dir=repo_dir,
            is_remote=is_remote,
            revision=revision,
            trust_remote_code=trust_remote_code,
            token=token,
            transformers_version=transformers.__version__,
            config_json=config_json,
            tokenizer_config_json=tok_cfg_json,
        )

        findings: list[CheckFinding] = []
        for suite_name in selected:
            _, fn = CHECK_SUITES[suite_name]
            try:
                suite_findings = fn(ctx)
                findings.extend(suite_findings)
            except Exception as exc:
                findings.append(
                    CheckFinding(
                        check_id=f"{suite_name}.unexpected_error",
                        suite=suite_name,
                        status=Status.FAIL,
                        title=f"Unexpected error in {suite_name} suite",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )

        duration_ms = int((time.perf_counter() - t0) * 1000)
        return DoctorReport(
            target=target,
            resolved_path=str(repo_dir),
            transformers_version=transformers.__version__,
            python_version=platform.python_version(),
            trust_remote_code=trust_remote_code,
            duration_ms=duration_ms,
            findings=findings,
        )
