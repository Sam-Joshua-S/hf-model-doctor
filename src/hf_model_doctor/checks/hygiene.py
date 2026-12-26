"""Hygiene checks: JSON syntax, Python AST syntax, auto_map targets, referenced files, README YAML frontmatter."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from hf_model_doctor.models import CheckContext, CheckFinding, Status

SUITE = "hygiene"

AUTO_MAP_CONFIG_FILES = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)


def _iter_auto_map_refs(auto_map: dict[str, Any]) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for auto_cls, target in auto_map.items():
        if isinstance(target, str) and target.strip():
            refs.append((auto_cls, target.strip()))
        elif isinstance(target, list):
            for item in target:
                if isinstance(item, str) and item.strip():
                    refs.append((auto_cls, item.strip()))
    return refs


def _module_defines_symbol(py_path: Path, symbol: str) -> tuple[bool, bool]:
    """Return (defined, has_star_import) via AST inspection without executing code."""
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    except Exception:
        return False, False

    has_star_import = False
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == symbol:
                return True, has_star_import
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == symbol:
                    return True, has_star_import
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == symbol:
                return True, has_star_import
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound == symbol:
                    return True, has_star_import
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star_import = True
                else:
                    bound = alias.asname or alias.name
                    if bound == symbol:
                        return True, has_star_import
    return False, has_star_import


def _check_json_files(ctx: CheckContext) -> tuple[list[CheckFinding], dict[str, Any]]:
    findings: list[CheckFinding] = []
    parsed_configs: dict[str, Any] = {}
    json_files = sorted(ctx.repo_dir.glob("*.json"))

    if not json_files:
        findings.append(
            CheckFinding(
                check_id="hygiene.json_syntax",
                suite=SUITE,
                status=Status.WARN,
                title="No root JSON config files found",
                message="Repository root contains no *.json files (expected config.json or tokenizer_config.json).",
            )
        )
        return findings, parsed_configs

    invalid_files: list[str] = []
    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            parsed_configs[jf.name] = data
        except Exception as exc:
            invalid_files.append(f"{jf.name}: {exc}")
            findings.append(
                CheckFinding(
                    check_id="hygiene.json_syntax",
                    suite=SUITE,
                    status=Status.FAIL,
                    title=f"Invalid JSON in {jf.name}",
                    message=str(exc),
                    file=jf.name,
                    reproducer=f'python -c "import json; json.load(open({jf.name!r}))"',
                )
            )

    if not invalid_files:
        findings.append(
            CheckFinding(
                check_id="hygiene.json_syntax",
                suite=SUITE,
                status=Status.PASS,
                title="Root JSON files are valid",
                message=f"Validated {len(json_files)} root JSON file(s) with no syntax errors.",
            )
        )
    return findings, parsed_configs


def _check_python_syntax(ctx: CheckContext) -> list[CheckFinding]:
    py_files = sorted(
        p for p in ctx.repo_dir.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    if not py_files:
        return [
            CheckFinding(
                check_id="hygiene.python_syntax",
                suite=SUITE,
                status=Status.SKIP,
                title="No custom Python files",
                message="No *.py files found in repository.",
            )
        ]

    findings: list[CheckFinding] = []
    bad = 0
    for pf in py_files:
        rel = str(pf.relative_to(ctx.repo_dir))
        try:
            ast.parse(pf.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            bad += 1
            findings.append(
                CheckFinding(
                    check_id="hygiene.python_syntax",
                    suite=SUITE,
                    status=Status.FAIL,
                    title=f"Python syntax error in {rel}",
                    message=f"Line {exc.lineno}: {exc.msg}",
                    file=rel,
                    reproducer=f'python -m py_compile "{rel}"',
                )
            )

    if bad == 0:
        findings.append(
            CheckFinding(
                check_id="hygiene.python_syntax",
                suite=SUITE,
                status=Status.PASS,
                title="Python files parse cleanly",
                message=f"Parsed {len(py_files)} Python file(s) via AST with no syntax errors.",
            )
        )
    return findings


def _check_auto_map_targets(ctx: CheckContext, parsed_configs: dict[str, Any]) -> list[CheckFinding]:
    findings: list[CheckFinding] = []
    total_refs = 0
    external_refs = 0
    errors = 0

    for cfg_name in AUTO_MAP_CONFIG_FILES:
        data = parsed_configs.get(cfg_name)
        if not isinstance(data, dict):
            continue
        auto_map = data.get("auto_map")
        if not isinstance(auto_map, dict):
            continue
        for auto_cls, ref in _iter_auto_map_refs(auto_map):
            total_refs += 1
            if "--" in ref:
                external_refs += 1
                continue
            if "." not in ref:
                errors += 1
                findings.append(
                    CheckFinding(
                        check_id="hygiene.auto_map_targets",
                        suite=SUITE,
                        status=Status.FAIL,
                        title=f"Malformed auto_map target for {auto_cls}",
                        message=f"{cfg_name} maps {auto_cls} to {ref!r}, expected 'module_name.ClassName'.",
                        file=cfg_name,
                    )
                )
                continue

            mod_name, sym_name = ref.rsplit(".", 1)
            mod_path = ctx.repo_dir / f"{mod_name.replace('.', '/')}.py"
            if not mod_path.exists():
                errors += 1
                findings.append(
                    CheckFinding(
                        check_id="hygiene.auto_map_targets",
                        suite=SUITE,
                        status=Status.FAIL,
                        title=f"Missing auto_map module {mod_name}.py",
                        message=f"{cfg_name} references {ref!r} for {auto_cls}, but {mod_path.name} does not exist.",
                        file=cfg_name,
                        reproducer=(
                            f'python -c "from transformers import AutoConfig; '
                            f'AutoConfig.from_pretrained({ctx.target!r}, trust_remote_code=True)"'
                        ),
                    )
                )
                continue

            defined, has_star = _module_defines_symbol(mod_path, sym_name)
            if not defined and not has_star:
                errors += 1
                findings.append(
                    CheckFinding(
                        check_id="hygiene.auto_map_targets",
                        suite=SUITE,
                        status=Status.FAIL,
                        title=f"Missing symbol {sym_name} in {mod_path.name}",
                        message=f"{cfg_name} maps {auto_cls} to {ref!r}, but {sym_name!r} is not defined or imported in {mod_path.name}.",
                        file=mod_path.name,
                    )
                )

    if total_refs == 0:
        return [
            CheckFinding(
                check_id="hygiene.auto_map_targets",
                suite=SUITE,
                status=Status.SKIP,
                title="No auto_map entries",
                message="No auto_map custom code references declared in config JSON files.",
            )
        ]

    if errors == 0:
        ext_note = f" ({external_refs} external repo ref(s) skipped)" if external_refs else ""
        findings.append(
            CheckFinding(
                check_id="hygiene.auto_map_targets",
                suite=SUITE,
                status=Status.PASS,
                title="All local auto_map targets exist",
                message=f"Verified {total_refs - external_refs} local auto_map target(s){ext_note}.",
            )
        )
    return findings


def _check_referenced_files(ctx: CheckContext, parsed_configs: dict[str, Any]) -> list[CheckFinding]:
    findings: list[CheckFinding] = []
    missing: list[tuple[str, str, str]] = []

    if "config.json" not in parsed_configs and not (ctx.repo_dir / "config.json").exists():
        findings.append(
            CheckFinding(
                check_id="hygiene.referenced_files",
                suite=SUITE,
                status=Status.WARN,
                title="Missing config.json",
                message="No config.json found at repository root; AutoConfig / AutoModel loading will fail.",
            )
        )

    tok_cfg = parsed_configs.get("tokenizer_config.json")
    if isinstance(tok_cfg, dict):
        for key in ("vocab_file", "merges_file", "tokenizer_file"):
            val = tok_cfg.get(key)
            if isinstance(val, str) and val and not val.startswith("/") and "://" not in val:
                if not (ctx.repo_dir / val).exists():
                    missing.append(("tokenizer_config.json", key, val))

    if missing:
        for cfg_name, key, val in missing:
            findings.append(
                CheckFinding(
                    check_id="hygiene.referenced_files",
                    suite=SUITE,
                    status=Status.FAIL,
                    title=f"Missing referenced file {val}",
                    message=f"{cfg_name} references {key}={val!r}, which does not exist in the repository.",
                    file=cfg_name,
                )
            )
    elif not findings:
        findings.append(
            CheckFinding(
                check_id="hygiene.referenced_files",
                suite=SUITE,
                status=Status.PASS,
                title="Referenced config files present",
                message="Core config.json and tokenizer file references resolved cleanly.",
            )
        )
    return findings


def _check_readme_frontmatter(ctx: CheckContext) -> list[CheckFinding]:
    readme = ctx.repo_dir / "README.md"
    if not readme.exists():
        readme = ctx.repo_dir / "readme.md"
    if not readme.exists():
        return [
            CheckFinding(
                check_id="hygiene.readme_frontmatter",
                suite=SUITE,
                status=Status.WARN,
                title="Missing README.md",
                message="Repository has no README.md model card.",
            )
        ]

    text = readme.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return [
            CheckFinding(
                check_id="hygiene.readme_frontmatter",
                suite=SUITE,
                status=Status.WARN,
                title="README.md has no YAML frontmatter",
                message="Model card lacks Hugging Face YAML metadata header (--- ... ---).",
                file=readme.name,
            )
        ]

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return [
            CheckFinding(
                check_id="hygiene.readme_frontmatter",
                suite=SUITE,
                status=Status.FAIL,
                title="Unterminated YAML frontmatter in README.md",
                message="README.md opens with '---' but has no closing '---' delimiter.",
                file=readme.name,
            )
        ]

    yaml_block = "\n".join(lines[1:end_idx])
    try:
        import yaml

        parsed = yaml.safe_load(yaml_block)
    except Exception as exc:
        return [
            CheckFinding(
                check_id="hygiene.readme_frontmatter",
                suite=SUITE,
                status=Status.FAIL,
                title="Invalid YAML frontmatter in README.md",
                message=str(exc),
                file=readme.name,
            )
        ]

    if parsed is not None and not isinstance(parsed, dict):
        return [
            CheckFinding(
                check_id="hygiene.readme_frontmatter",
                suite=SUITE,
                status=Status.FAIL,
                title="README.md YAML frontmatter is not a mapping",
                message=f"Expected YAML mapping (dict), got {type(parsed).__name__}.",
                file=readme.name,
            )
        ]

    return [
        CheckFinding(
            check_id="hygiene.readme_frontmatter",
            suite=SUITE,
            status=Status.PASS,
            title="README.md YAML frontmatter is valid",
            message=f"Parsed {len(parsed or {})} metadata key(s) from {readme.name}.",
            file=readme.name,
        )
    ]


def run(ctx: CheckContext) -> list[CheckFinding]:
    findings: list[CheckFinding] = []
    json_findings, parsed_configs = _check_json_files(ctx)
    findings.extend(json_findings)
    if isinstance(parsed_configs.get("config.json"), dict):
        ctx.config_json = parsed_configs["config.json"]
    if isinstance(parsed_configs.get("tokenizer_config.json"), dict):
        ctx.tokenizer_config_json = parsed_configs["tokenizer_config.json"]

    findings.extend(_check_python_syntax(ctx))
    findings.extend(_check_auto_map_targets(ctx, parsed_configs))
    findings.extend(_check_referenced_files(ctx, parsed_configs))
    findings.extend(_check_readme_frontmatter(ctx))
    return findings
