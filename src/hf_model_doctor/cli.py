"""Command-line interface for hf-model-doctor (pure argparse, zero extra CLI deps)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from hf_model_doctor import __version__
from hf_model_doctor.checks import CHECK_SUITES
from hf_model_doctor.reporters import FORMATTERS, render_report
from hf_model_doctor.runner import run_checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hf-model-doctor",
        description="Pre-release linter and compatibility checker for Hugging Face model repositories.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    chk = sub.add_parser(
        "check",
        help="Run diagnostic checks against a local model directory or Hugging Face repo ID.",
    )
    chk.add_argument(
        "target",
        help="Local directory path or Hugging Face repo ID (e.g. Qwen/Qwen2.5-0.5B-Instruct).",
    )
    chk.add_argument(
        "--checks",
        default="all",
        help="Comma-separated list of check suites or 'all' (default: all).",
    )
    chk.add_argument(
        "--format",
        choices=list(FORMATTERS.keys()),
        default="text",
        help="Output format (default: text).",
    )
    chk.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write formatted report to this file path instead of stdout.",
    )
    chk.add_argument(
        "--fail-on",
        choices=["error", "warning", "none"],
        default="error",
        help="Exit non-zero on FAIL ('error'), FAIL or WARN ('warning'), or never ('none'). Default: error.",
    )
    trc_group = chk.add_mutually_exclusive_group()
    trc_group.add_argument(
        "--trust-remote-code",
        dest="trust_remote_code",
        action="store_true",
        help="Allow executing custom Python modules declared in auto_map.",
    )
    trc_group.add_argument(
        "--no-trust-remote-code",
        dest="trust_remote_code",
        action="store_false",
        help="Disable executing custom Python modules (default).",
    )
    chk.set_defaults(trust_remote_code=False)
    chk.add_argument(
        "--revision",
        default=None,
        help="Hugging Face branch, tag, or commit SHA (remote repos only).",
    )
    chk.add_argument(
        "--token",
        default=None,
        help="Hugging Face access token (defaults to HF_TOKEN environment variable).",
    )

    sub.add_parser("list-checks", help="List available check suites.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-checks":
        for name, (desc, _) in CHECK_SUITES.items():
            print(f"{name:22s} {desc}")
        return 0

    if args.command != "check":
        parser.print_help()
        return 2

    token = args.token or os.environ.get("HF_TOKEN") or None
    try:
        report = run_checks(
            args.target,
            checks=args.checks,
            trust_remote_code=args.trust_remote_code,
            revision=args.revision,
            token=token,
        )
    except Exception as exc:
        print(f"hf-model-doctor: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    rendered = render_report(report, fmt=args.format)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    return report.exit_code(fail_on=args.fail_on)


if __name__ == "__main__":
    sys.exit(main())
