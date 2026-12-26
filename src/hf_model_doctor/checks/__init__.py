"""Registry of all hf-model-doctor check suites."""

from __future__ import annotations

from typing import Callable

from hf_model_doctor.checks import (
    chat_template,
    config_roundtrip,
    hygiene,
    processor_checks,
    tokenizer_checks,
    transformers_compat,
)
from hf_model_doctor.models import CheckContext, CheckFinding

CheckFn = Callable[[CheckContext], list[CheckFinding]]

CHECK_SUITES: dict[str, tuple[str, CheckFn]] = {
    "hygiene": (
        "JSON/Python syntax, auto_map targets, referenced files, README YAML frontmatter",
        hygiene.run,
    ),
    "config_roundtrip": (
        "AutoConfig save_pretrained() -> from_pretrained() and from_dict(to_dict()) drift",
        config_roundtrip.run,
    ),
    "transformers_compat": (
        "auto_map dynamic imports, tie_weights v5 signature, and meta-device instantiation",
        transformers_compat.run,
    ),
    "tokenizer": (
        "return_tensors parity (EN & CJK), encode parity, batched padding, and truncation",
        tokenizer_checks.run,
    ),
    "processor": (
        "Single vs batch text/image, kwargs forwarding, video preprocessing, audio formats",
        processor_checks.run,
    ),
    "chat_template": (
        "Jinja2 syntax, tool definitions, dict & JSON-string tool args, tool results, parallel calls",
        chat_template.run,
    ),
}

__all__ = ["CHECK_SUITES"]
