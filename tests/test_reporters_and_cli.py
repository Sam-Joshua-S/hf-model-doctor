"""Tests for output reporters (text, json, markdown, sarif) and CLI flags/exit codes."""

from __future__ import annotations

import json
from pathlib import Path

from hf_model_doctor.cli import main
from hf_model_doctor.models import CheckFinding, DoctorReport, Status
from hf_model_doctor.reporters import render_report


def _sample_report() -> DoctorReport:
    return DoctorReport(
        target="demo/model",
        resolved_path="/tmp/demo",
        transformers_version="5.0.0",
        python_version="3.12.0",
        trust_remote_code=True,
        duration_ms=42,
        findings=[
            CheckFinding("hygiene.json_syntax", "hygiene", Status.PASS, "JSON ok", "All good"),
            CheckFinding("hygiene.readme", "hygiene", Status.WARN, "No frontmatter", "Missing YAML", file="README.md"),
            CheckFinding(
                "chat_template.tool_call_string_args",
                "chat_template",
                Status.FAIL,
                "String args crashed",
                "UndefinedError",
                reproducer="tok.apply_chat_template(msgs)",
                file="chat_template.jinja",
            ),
            CheckFinding("processor.detect", "processor", Status.SKIP, "No processor", "Text-only"),
        ],
    )


def test_reporters_all_formats():
    report = _sample_report()

    txt = render_report(report, "text")
    assert "demo/model" in txt
    assert "[FAIL]" in txt
    assert "Reproducer:" in txt
    assert "1 PASS, 1 WARN, 1 FAIL, 1 SKIP" in txt

    js = json.loads(render_report(report, "json"))
    assert js["counts"] == {"PASS": 1, "WARN": 1, "FAIL": 1, "SKIP": 1}
    assert len(js["findings"]) == 4

    md = render_report(report, "markdown")
    assert "| **FAIL** |" in md
    assert "<details>" in md

    sarif = json.loads(render_report(report, "sarif"))
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert len(results) == 2  # only WARN + FAIL
    assert {r["level"] for r in results} == {"warning", "error"}
    assert results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "README.md"


def test_cli_list_checks(capsys):
    rc = main(["list-checks"])
    assert rc == 0
    out = capsys.readouterr().out
    for suite in ("hygiene", "config_roundtrip", "transformers_compat", "tokenizer", "processor", "chat_template"):
        assert suite in out


def test_cli_exit_codes_and_output_file(make_repo, tmp_path: Path, capsys):
    # Repo with missing README (WARN) and broken JSON (FAIL)
    repo = make_repo({"config.json": "{broken"}, name="cli_broken")

    assert main(["check", str(repo), "--checks", "hygiene", "--fail-on", "error"]) == 1
    assert main(["check", str(repo), "--checks", "hygiene", "--fail-on", "none"]) == 0

    out_file = tmp_path / "report.sarif"
    rc = main(["check", str(repo), "--checks", "hygiene", "--format", "sarif", "-o", str(out_file), "--fail-on", "none"])
    assert rc == 0
    sarif = json.loads(out_file.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1

    # Repo with valid JSON + valid README -> PASS on hygiene
    clean_repo = make_repo(
        {"config.json": {"model_type": "gpt2"}, "README.md": "---\nlicense: mit\n---\n"},
        name="cli_clean",
    )
    assert main(["check", str(clean_repo), "--checks", "hygiene", "--fail-on", "warning"]) == 0

    # Unknown suite returns exit code 2
    assert main(["check", str(clean_repo), "--checks", "nonexistent_suite"]) == 2
