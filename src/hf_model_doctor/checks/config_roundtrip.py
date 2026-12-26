"""Config serialization round-trip checks: catches silent field downgrades/drift on save_pretrained() and from_dict()."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from hf_model_doctor.models import CheckContext, CheckFinding, Status

SUITE = "config_roundtrip"

IGNORED_DIFF_KEYS = {
    "_name_or_path",
    "transformers_version",
    "torch_dtype",
    "dtype",
    "_commit_hash",
    "auto_map",
}


def _diff_dicts(before: Any, after: Any, prefix: str = "") -> list[str]:
    diffs: list[str] = []
    if isinstance(before, dict) and isinstance(after, dict):
        all_keys = sorted(set(before.keys()) | set(after.keys()))
        for key in all_keys:
            if key in IGNORED_DIFF_KEYS:
                continue
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in after:
                diffs.append(f"{path}: {before[key]!r} -> <MISSING>")
            elif key not in before:
                diffs.append(f"{path}: <MISSING> -> {after[key]!r}")
            else:
                diffs.extend(_diff_dicts(before[key], after[key], path))
        return diffs

    if before != after:
        if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
            if list(before) == list(after):
                return diffs
        diffs.append(f"{prefix}: {before!r} -> {after!r}")
    return diffs


def run(ctx: CheckContext) -> list[CheckFinding]:
    cfg_path = ctx.repo_dir / "config.json"
    if not cfg_path.exists():
        return [
            CheckFinding(
                check_id="config_roundtrip.load",
                suite=SUITE,
                status=Status.SKIP,
                title="No config.json present",
                message="Skipped config round-trip checks because config.json was not found.",
            )
        ]

    has_custom_config = bool(
        isinstance(ctx.config_json, dict)
        and isinstance(ctx.config_json.get("auto_map"), dict)
        and "AutoConfig" in ctx.config_json["auto_map"]
    )
    if has_custom_config and not ctx.trust_remote_code:
        return [
            CheckFinding(
                check_id="config_roundtrip.load",
                suite=SUITE,
                status=Status.SKIP,
                title="Custom AutoConfig requires --trust-remote-code",
                message="config.json declares auto_map.AutoConfig; re-run with --trust-remote-code to verify round-trip serialization.",
                file="config.json",
            )
        ]

    from transformers import AutoConfig

    findings: list[CheckFinding] = []
    try:
        cfg = AutoConfig.from_pretrained(str(ctx.repo_dir), trust_remote_code=ctx.trust_remote_code)
    except Exception as exc:
        return [
            CheckFinding(
                check_id="config_roundtrip.load",
                suite=SUITE,
                status=Status.FAIL,
                title="AutoConfig.from_pretrained() failed",
                message=f"{type(exc).__name__}: {exc}",
                file="config.json",
                reproducer=(
                    f"from transformers import AutoConfig\n"
                    f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})"
                ),
            )
        ]

    original_dict = cfg.to_dict()

    # 1. save_pretrained() -> from_pretrained()
    try:
        with tempfile.TemporaryDirectory(prefix="hf-doctor-cfg-") as tmpdir:
            tmp_path = Path(tmpdir)
            cfg.save_pretrained(tmp_path)
            for py_file in ctx.repo_dir.glob("*.py"):
                dest = tmp_path / py_file.name
                if not dest.exists():
                    shutil.copy2(py_file, dest)
            reloaded = AutoConfig.from_pretrained(str(tmp_path), trust_remote_code=ctx.trust_remote_code)
            reloaded_dict = reloaded.to_dict()
            diffs = _diff_dicts(original_dict, reloaded_dict)
            if diffs:
                preview = "; ".join(diffs[:8])
                if len(diffs) > 8:
                    preview += f" (+{len(diffs) - 8} more)"
                findings.append(
                    CheckFinding(
                        check_id="config_roundtrip.save_load_drift",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="Config silent drift on save_pretrained() -> from_pretrained()",
                        message=f"{len(diffs)} field(s) changed after round-trip: {preview}",
                        file="config.json",
                        details={"diffs": diffs},
                        reproducer=(
                            f"import tempfile\n"
                            f"from transformers import AutoConfig\n"
                            f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})\n"
                            f"with tempfile.TemporaryDirectory() as d:\n"
                            f"    cfg.save_pretrained(d)\n"
                            f"    cfg2 = AutoConfig.from_pretrained(d, trust_remote_code={ctx.trust_remote_code})\n"
                            f"    assert cfg.to_dict() == cfg2.to_dict()"
                        ),
                    )
                )
            else:
                findings.append(
                    CheckFinding(
                        check_id="config_roundtrip.save_load_drift",
                        suite=SUITE,
                        status=Status.PASS,
                        title="save_pretrained() -> from_pretrained() round-trip clean",
                        message=f"Reloaded {type(cfg).__name__} with zero field drift.",
                        file="config.json",
                    )
                )
    except Exception as exc:
        findings.append(
            CheckFinding(
                check_id="config_roundtrip.save_load_drift",
                suite=SUITE,
                status=Status.FAIL,
                title="save_pretrained() -> from_pretrained() crashed",
                message=f"{type(exc).__name__}: {exc}",
                file="config.json",
                reproducer=(
                    f"import tempfile\n"
                    f"from transformers import AutoConfig\n"
                    f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})\n"
                    f"with tempfile.TemporaryDirectory() as d:\n"
                    f"    cfg.save_pretrained(d)\n"
                    f"    AutoConfig.from_pretrained(d, trust_remote_code={ctx.trust_remote_code})"
                ),
            )
        )

    # 2. from_dict(to_dict())
    try:
        rebuilt = type(cfg).from_dict(original_dict)
        rebuilt_dict = rebuilt.to_dict()
        diffs = _diff_dicts(original_dict, rebuilt_dict)
        if diffs:
            preview = "; ".join(diffs[:8])
            if len(diffs) > 8:
                preview += f" (+{len(diffs) - 8} more)"
            findings.append(
                CheckFinding(
                    check_id="config_roundtrip.dict_roundtrip",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Config silent drift on from_dict(to_dict())",
                    message=f"{len(diffs)} field(s) changed on from_dict(to_dict()): {preview}",
                    file="config.json",
                    details={"diffs": diffs},
                    reproducer=(
                        f"from transformers import AutoConfig\n"
                        f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})\n"
                        f"cfg2 = type(cfg).from_dict(cfg.to_dict())\n"
                        f"assert cfg.to_dict() == cfg2.to_dict()"
                    ),
                )
            )
        else:
            findings.append(
                CheckFinding(
                    check_id="config_roundtrip.dict_roundtrip",
                    suite=SUITE,
                    status=Status.PASS,
                    title="from_dict(to_dict()) round-trip clean",
                    message=f"{type(cfg).__name__}.from_dict(to_dict()) preserved all fields.",
                    file="config.json",
                )
            )
    except Exception as exc:
        findings.append(
            CheckFinding(
                check_id="config_roundtrip.dict_roundtrip",
                suite=SUITE,
                status=Status.FAIL,
                title="from_dict(to_dict()) crashed",
                message=f"{type(exc).__name__}: {exc}",
                file="config.json",
                reproducer=(
                    f"from transformers import AutoConfig\n"
                    f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})\n"
                    f"type(cfg).from_dict(cfg.to_dict())"
                ),
            )
        )

    return findings
