"""Output formatters for DoctorReport: text, json, markdown, and SARIF 2.1.0."""

from __future__ import annotations

import json
from typing import Any

from hf_model_doctor import __version__
from hf_model_doctor.models import DoctorReport, Status


def format_text(report: DoctorReport) -> str:
    counts = report.counts
    lines: list[str] = [
        f"hf-model-doctor v{__version__} — {report.target}",
        f"transformers {report.transformers_version} | Python {report.python_version} | "
        f"trust_remote_code={report.trust_remote_code} | {report.duration_ms} ms",
        "-" * 76,
    ]

    by_suite: dict[str, list] = {}
    for f in report.findings:
        by_suite.setdefault(f.suite, []).append(f)

    for suite, items in by_suite.items():
        lines.append(f"\n[{suite}]")
        for f in items:
            badge = f"[{f.status.value:4s}]"
            loc = f" ({f.file})" if f.file else ""
            lines.append(f"  {badge} {f.title}{loc}")
            if f.message:
                lines.append(f"         {f.message}")
            if f.status in (Status.FAIL, Status.WARN) and f.reproducer:
                lines.append("         Reproducer:")
                for rline in f.reproducer.splitlines():
                    lines.append(f"           {rline}")

    lines.append("\n" + "-" * 76)
    lines.append(
        f"Summary: {counts['PASS']} PASS, {counts['WARN']} WARN, "
        f"{counts['FAIL']} FAIL, {counts['SKIP']} SKIP"
    )
    return "\n".join(lines) + "\n"


def format_json(report: DoctorReport) -> str:
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"


def format_markdown(report: DoctorReport) -> str:
    counts = report.counts
    icon = {
        Status.PASS: "PASS",
        Status.WARN: "WARN",
        Status.FAIL: "FAIL",
        Status.SKIP: "SKIP",
    }
    lines: list[str] = [
        f"## hf-model-doctor report: `{report.target}`",
        "",
        f"- **transformers**: `{report.transformers_version}` | **Python**: `{report.python_version}` | "
        f"**trust_remote_code**: `{report.trust_remote_code}` | **Duration**: `{report.duration_ms} ms`",
        f"- **Summary**: **{counts['PASS']} PASS** · **{counts['WARN']} WARN** · **{counts['FAIL']} FAIL** · **{counts['SKIP']} SKIP**",
        "",
        "| Status | Suite | Check | Details |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for f in report.findings:
        msg = f.message.replace("|", "\\|").replace("\n", " ")
        title = f.title.replace("|", "\\|")
        lines.append(f"| **{icon[f.status]}** | `{f.suite}` | {title} | {msg} |")

    repro_items = [f for f in report.findings if f.status in (Status.FAIL, Status.WARN) and f.reproducer]
    if repro_items:
        lines.append("")
        lines.append("### Reproducers")
        for f in repro_items:
            lines.append("")
            lines.append(f"<details><summary><code>{f.check_id}</code> — {f.title}</summary>")
            lines.append("")
            lines.append("```python")
            lines.append(f.reproducer or "")
            lines.append("```")
            lines.append("</details>")

    return "\n".join(lines) + "\n"


def format_sarif(report: DoctorReport) -> str:
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    level_map = {
        Status.FAIL: "error",
        Status.WARN: "warning",
    }

    for f in report.findings:
        if f.status not in (Status.FAIL, Status.WARN):
            continue
        if f.check_id not in rules_map:
            rules_map[f.check_id] = {
                "id": f.check_id,
                "name": f.check_id,
                "shortDescription": {"text": f.title},
            }
        result_obj: dict[str, Any] = {
            "ruleId": f.check_id,
            "level": level_map[f.status],
            "message": {"text": f"{f.title}: {f.message}"},
        }
        if f.file:
            result_obj["locations"] = [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": f.file},
                    }
                }
            ]
        results.append(result_obj)

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "hf-model-doctor",
                        "version": __version__,
                        "informationUri": "https://github.com/Sam-Joshua-S/hf-model-doctor",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2, ensure_ascii=False) + "\n"


FORMATTERS = {
    "text": format_text,
    "json": format_json,
    "markdown": format_markdown,
    "sarif": format_sarif,
}


def render_report(report: DoctorReport, fmt: str = "text") -> str:
    if fmt not in FORMATTERS:
        raise ValueError(f"Unsupported format {fmt!r}. Choose from: {', '.join(FORMATTERS)}")
    return FORMATTERS[fmt](report)
