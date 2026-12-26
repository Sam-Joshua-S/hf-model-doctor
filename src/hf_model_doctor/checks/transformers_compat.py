"""Transformers compatibility checks: auto_map dynamic imports, tie_weights v5 signature, and meta-device init."""

from __future__ import annotations

import inspect
import json

from hf_model_doctor.models import CheckContext, CheckFinding, Status

SUITE = "transformers_compat"

AUTO_MAP_FILES = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)


def _collect_auto_map(ctx: CheckContext) -> list[tuple[str, str, str]]:
    """Return list of (cfg_file, auto_cls, ref) for all local auto_map entries."""
    entries: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for fname in AUTO_MAP_FILES:
        path = ctx.repo_dir / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        auto_map = data.get("auto_map")
        if not isinstance(auto_map, dict):
            continue
        for auto_cls, target in auto_map.items():
            targets = [target] if isinstance(target, str) else (target if isinstance(target, list) else [])
            for item in targets:
                if isinstance(item, str) and item.strip() and "--" not in item:
                    key = (auto_cls, item.strip())
                    if key not in seen:
                        seen.add(key)
                        entries.append((fname, auto_cls, item.strip()))
    return entries


def _is_transformers_v5(version_str: str) -> bool:
    try:
        major = int(version_str.split(".")[0])
        return major >= 5
    except Exception:
        return False


def _check_tie_weights_signature(cls: type, is_v5: bool, target: str) -> CheckFinding | None:
    from transformers import PreTrainedModel

    if not (isinstance(cls, type) and issubclass(cls, PreTrainedModel)):
        return None

    defining_cls = None
    for base in cls.__mro__:
        if "tie_weights" in base.__dict__:
            defining_cls = base
            break
    if defining_cls is None or defining_cls.__module__.startswith("transformers."):
        return None

    sig = inspect.signature(defining_cls.tie_weights)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    param_names = {p.name for p in params}

    if has_var_kw or ("recompute_mapping" in param_names and "missing_keys" in param_names):
        return CheckFinding(
            check_id="transformers_compat.tie_weights_signature",
            suite=SUITE,
            status=Status.PASS,
            title=f"{cls.__name__}.tie_weights accepts transformers v5 kwargs",
            message=f"Signature {cls.__name__}.tie_weights{sig} is compatible with v4 and v5.",
        )

    status = Status.FAIL if is_v5 else Status.WARN
    return CheckFinding(
        check_id="transformers_compat.tie_weights_signature",
        suite=SUITE,
        status=status,
        title=f"{cls.__name__}.tie_weights{sig} rejects transformers v5 kwargs",
        message=(
            f"Custom override {defining_cls.__name__}.tie_weights{sig} does not accept **kwargs "
            "(transformers v5 passes missing_keys / recompute_mapping). Forward *args, **kwargs to super().tie_weights()."
        ),
        reproducer=(
            f"from transformers import AutoConfig, AutoModel\n"
            f"# On transformers >= 5, loading calls model.tie_weights(missing_keys=..., recompute_mapping=...)\n"
            f"# {defining_cls.__name__}.tie_weights{sig} raises TypeError"
        ),
    )


def run(ctx: CheckContext) -> list[CheckFinding]:
    entries = _collect_auto_map(ctx)
    if not entries:
        return [
            CheckFinding(
                check_id="transformers_compat.auto_map_imports",
                suite=SUITE,
                status=Status.SKIP,
                title="No local auto_map custom modules",
                message="Repository uses built-in transformers classes (no local auto_map entries to import).",
            )
        ]

    if not ctx.trust_remote_code:
        return [
            CheckFinding(
                check_id="transformers_compat.auto_map_imports",
                suite=SUITE,
                status=Status.SKIP,
                title="Custom auto_map checks require --trust-remote-code",
                message=f"Found {len(entries)} local auto_map target(s); re-run with --trust-remote-code to test imports and meta-device init.",
            )
        ]

    from transformers import AutoConfig, PreTrainedModel
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    findings: list[CheckFinding] = []
    imported_models: list[tuple[str, str, type]] = []
    import_failures = 0
    is_v5 = _is_transformers_v5(ctx.transformers_version)

    for cfg_file, auto_cls, ref in entries:
        try:
            cls = get_class_from_dynamic_module(ref, str(ctx.repo_dir))
            if isinstance(cls, type) and issubclass(cls, PreTrainedModel):
                imported_models.append((auto_cls, ref, cls))
        except Exception as exc:
            import_failures += 1
            findings.append(
                CheckFinding(
                    check_id="transformers_compat.auto_map_imports",
                    suite=SUITE,
                    status=Status.FAIL,
                    title=f"Failed to import {auto_cls} ({ref})",
                    message=f"{type(exc).__name__}: {exc} (transformers {ctx.transformers_version})",
                    file=f"{ref.rsplit('.', 1)[0]}.py" if "." in ref else cfg_file,
                    reproducer=(
                        f"from transformers.dynamic_module_utils import get_class_from_dynamic_module\n"
                        f"get_class_from_dynamic_module({ref!r}, {ctx.target!r})"
                    ),
                )
            )

    if import_failures == 0:
        findings.append(
            CheckFinding(
                check_id="transformers_compat.auto_map_imports",
                suite=SUITE,
                status=Status.PASS,
                title="All auto_map classes imported cleanly",
                message=f"Imported {len(entries)} custom class(es) on transformers {ctx.transformers_version}.",
            )
        )

    seen_model_classes: set[type] = set()
    for _, _, cls in imported_models:
        if cls in seen_model_classes:
            continue
        seen_model_classes.add(cls)
        tw_finding = _check_tie_weights_signature(cls, is_v5, ctx.target)
        if tw_finding is not None:
            findings.append(tw_finding)

    if imported_models and (ctx.repo_dir / "config.json").exists():
        try:
            import torch
        except ImportError:
            findings.append(
                CheckFinding(
                    check_id="transformers_compat.meta_init",
                    suite=SUITE,
                    status=Status.SKIP,
                    title="torch not installed; skipping meta-device init",
                    message="Install torch to verify meta-device model instantiation.",
                )
            )
            return findings

        try:
            cfg = AutoConfig.from_pretrained(str(ctx.repo_dir), trust_remote_code=True)
        except Exception:
            return findings

        tested = 0
        for auto_cls, ref, cls in imported_models:
            if tested >= 2:
                break
            tested += 1
            try:
                with torch.device("meta"):
                    model = cls(cfg)
                if is_v5:
                    try:
                        model.tie_weights(recompute_mapping=False)
                    except TypeError as tw_exc:
                        findings.append(
                            CheckFinding(
                                check_id="transformers_compat.meta_init",
                                suite=SUITE,
                                status=Status.FAIL,
                                title=f"{cls.__name__}.tie_weights() crashed on transformers {ctx.transformers_version}",
                                message=f"{type(tw_exc).__name__}: {tw_exc}",
                                file=f"{ref.rsplit('.', 1)[0]}.py" if "." in ref else None,
                                reproducer=(
                                    f"import torch\n"
                                    f"from transformers import AutoConfig, {auto_cls}\n"
                                    f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code=True)\n"
                                    f"with torch.device('meta'):\n"
                                    f"    m = {auto_cls}.from_config(cfg, trust_remote_code=True)\n"
                                    f"m.tie_weights(recompute_mapping=False)"
                                ),
                            )
                        )
                        continue
                findings.append(
                    CheckFinding(
                        check_id="transformers_compat.meta_init",
                        suite=SUITE,
                        status=Status.PASS,
                        title=f"Meta-device instantiation passed for {cls.__name__}",
                        message=f"Instantiated {cls.__name__} on meta device with 0 weight bytes downloaded.",
                    )
                )
            except Exception as exc:
                msg = str(exc)
                if isinstance(exc, ImportError) and "not found in your environment" in msg.lower():
                    findings.append(
                        CheckFinding(
                            check_id="transformers_compat.meta_init",
                            suite=SUITE,
                            status=Status.SKIP,
                            title=f"Skipped meta-device init for {cls.__name__} (missing optional dependency)",
                            message=msg,
                            file=f"{ref.rsplit('.', 1)[0]}.py" if "." in ref else None,
                        )
                    )
                    continue
                is_meta_limitation = any(
                    hint in msg.lower()
                    for hint in ("meta", "item()", "cannot copy out of meta", "data-dependent")
                )
                findings.append(
                    CheckFinding(
                        check_id="transformers_compat.meta_init",
                        suite=SUITE,
                        status=Status.WARN if is_meta_limitation else Status.FAIL,
                        title=(
                            f"{cls.__name__} init incompatible with meta device"
                            if is_meta_limitation
                            else f"{cls.__name__} instantiation failed on transformers {ctx.transformers_version}"
                        ),
                        message=f"{type(exc).__name__}: {msg}",
                        file=f"{ref.rsplit('.', 1)[0]}.py" if "." in ref else None,
                        reproducer=(
                            f"import torch\n"
                            f"from transformers import AutoConfig\n"
                            f"from transformers.dynamic_module_utils import get_class_from_dynamic_module\n"
                            f"cfg = AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code=True)\n"
                            f"cls = get_class_from_dynamic_module({ref!r}, {ctx.target!r})\n"
                            f"with torch.device('meta'):\n"
                            f"    cls(cfg)"
                        ),
                    )
                )

    return findings
