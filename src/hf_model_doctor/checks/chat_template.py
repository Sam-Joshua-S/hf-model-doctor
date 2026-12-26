"""Chat template Jinja2 tool-calling & agent-trace checks."""

from __future__ import annotations

import datetime
import json
from typing import Any

from jinja2 import TemplateSyntaxError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from hf_model_doctor.models import CheckContext, CheckFinding, Status

SUITE = "chat_template"

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    }
]


def _extract_token_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return ""


def _load_template_source(ctx: CheckContext) -> tuple[str | None, str | None, dict[str, str]]:
    """Return (template_source, source_filename, special_tokens)."""
    tok_cfg: dict[str, Any] = {}
    tok_cfg_path = ctx.repo_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        try:
            loaded = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                tok_cfg = loaded
        except Exception:
            pass

    special_tokens = {
        "bos_token": _extract_token_str(tok_cfg.get("bos_token")),
        "eos_token": _extract_token_str(tok_cfg.get("eos_token")),
        "unk_token": _extract_token_str(tok_cfg.get("unk_token")),
        "pad_token": _extract_token_str(tok_cfg.get("pad_token")),
    }

    jinja_file = ctx.repo_dir / "chat_template.jinja"
    if jinja_file.exists():
        return jinja_file.read_text(encoding="utf-8"), "chat_template.jinja", special_tokens

    ct_json = ctx.repo_dir / "chat_template.json"
    if ct_json.exists():
        try:
            data = json.loads(ct_json.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("chat_template"), str):
                return data["chat_template"], "chat_template.json", special_tokens
        except Exception:
            pass

    ct = tok_cfg.get("chat_template")
    if isinstance(ct, str) and ct.strip():
        return ct, "tokenizer_config.json", special_tokens
    if isinstance(ct, list):
        for preferred in ("tool_use", "default"):
            for item in ct:
                if isinstance(item, dict) and item.get("name") == preferred and isinstance(item.get("template"), str):
                    return item["template"], "tokenizer_config.json", special_tokens
        for item in ct:
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                return item["template"], "tokenizer_config.json", special_tokens

    return None, None, special_tokens


def _build_env() -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )

    def _tojson(val: Any, ensure_ascii: bool = False, indent: int | None = None, separators=None, sort_keys: bool = False) -> str:
        return json.dumps(val, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    def _strftime_now(fmt: str) -> str:
        return datetime.datetime.now(datetime.timezone.utc).strftime(fmt)

    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env


def run(ctx: CheckContext) -> list[CheckFinding]:
    source, source_file, special_tokens = _load_template_source(ctx)
    if not source:
        return [
            CheckFinding(
                check_id="chat_template.detect",
                suite=SUITE,
                status=Status.SKIP,
                title="No chat template found",
                message="Skipped chat template checks (no chat_template.jinja, chat_template.json, or tokenizer_config.json chat_template).",
            )
        ]

    env = _build_env()
    try:
        tmpl = env.from_string(source)
    except TemplateSyntaxError as exc:
        return [
            CheckFinding(
                check_id="chat_template.syntax",
                suite=SUITE,
                status=Status.FAIL,
                title=f"Jinja2 syntax error in {source_file}",
                message=f"Line {exc.lineno}: {exc.message}",
                file=source_file,
            )
        ]

    def render(messages: list[dict[str, Any]], **kwargs: Any) -> str:
        vars_dict = {
            **special_tokens,
            "messages": messages,
            "add_generation_prompt": kwargs.pop("add_generation_prompt", True),
            **kwargs,
        }
        return tmpl.render(**vars_dict)

    findings: list[CheckFinding] = []

    try:
        out = render([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ])
        if "Hello" not in out or "How are you?" not in out:
            findings.append(
                CheckFinding(
                    check_id="chat_template.basic_render",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Basic chat render dropped message content",
                    message="Rendered output did not contain expected user message text.",
                    file=source_file,
                )
            )
        else:
            findings.append(
                CheckFinding(
                    check_id="chat_template.basic_render",
                    suite=SUITE,
                    status=Status.PASS,
                    title="Basic chat template rendering passed",
                    message=f"Rendered multi-turn user/assistant conversation cleanly from {source_file}.",
                    file=source_file,
                )
            )
    except Exception as exc:
        findings.append(
            CheckFinding(
                check_id="chat_template.basic_render",
                suite=SUITE,
                status=Status.FAIL,
                title="Basic chat template rendering crashed",
                message=f"{type(exc).__name__}: {exc}",
                file=source_file,
                reproducer=(
                    f"from transformers import AutoTokenizer\n"
                    f"tok = AutoTokenizer.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})\n"
                    f"tok.apply_chat_template([{{'role': 'user', 'content': 'Hello'}}], tokenize=False, add_generation_prompt=True)"
                ),
            )
        )
        return findings

    supports_tools = ("tools" in source) or ("tool_calls" in source)
    if not supports_tools:
        findings.append(
            CheckFinding(
                check_id="chat_template.tool_calling",
                suite=SUITE,
                status=Status.SKIP,
                title="Template does not declare tool calling",
                message=f"{source_file} does not reference 'tools' or 'tool_calls'; skipped tool-calling checks.",
                file=source_file,
            )
        )
    else:
        try:
            out_tools = render(
                [{"role": "user", "content": "What is the weather in Chennai?"}],
                tools=SAMPLE_TOOLS,
            )
            if "get_weather" not in out_tools:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_definition",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="Tool definition was not rendered into prompt",
                        message="Passed tools=[get_weather], but 'get_weather' did not appear in the rendered prompt.",
                        file=source_file,
                    )
                )
            else:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_definition",
                        suite=SUITE,
                        status=Status.PASS,
                        title="Tool definition injection passed",
                        message="Tool schema ('get_weather') rendered into prompt.",
                        file=source_file,
                    )
                )
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="chat_template.tool_definition",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Tool definition rendering crashed",
                    message=f"{type(exc).__name__}: {exc}",
                    file=source_file,
                )
            )

        dict_call_msgs = [
            {"role": "user", "content": "What is the weather in Chennai?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Chennai"}},
                    }
                ],
            },
        ]
        try:
            out_dict = render(dict_call_msgs, tools=SAMPLE_TOOLS, add_generation_prompt=False)
            if "get_weather" not in out_dict or "Chennai" not in out_dict:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_call_dict_args",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="Tool call (dict arguments) dropped function name or args",
                        message="Rendered output missing 'get_weather' or 'Chennai'.",
                        file=source_file,
                    )
                )
            else:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_call_dict_args",
                        suite=SUITE,
                        status=Status.PASS,
                        title="Tool call with dict arguments passed",
                        message="Assistant tool_calls with dict arguments rendered cleanly.",
                        file=source_file,
                    )
                )
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="chat_template.tool_call_dict_args",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Tool call with dict arguments crashed",
                    message=f"{type(exc).__name__}: {exc}",
                    file=source_file,
                )
            )

        str_call_msgs = [
            {"role": "user", "content": "What is the weather in Chennai?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Chennai"}'},
                    }
                ],
            },
        ]
        try:
            out_str = render(str_call_msgs, tools=SAMPLE_TOOLS, add_generation_prompt=False)
            if "get_weather" not in out_str or "Chennai" not in out_str:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_call_string_args",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="Tool call (JSON-string arguments) dropped function name or args",
                        message="Rendered output missing 'get_weather' or 'Chennai' when arguments is a JSON string.",
                        file=source_file,
                    )
                )
            else:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_call_string_args",
                        suite=SUITE,
                        status=Status.PASS,
                        title="Tool call with stringified JSON arguments passed",
                        message="Template handled OpenAI-style stringified JSON arguments cleanly.",
                        file=source_file,
                    )
                )
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="chat_template.tool_call_string_args",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Tool call with stringified JSON arguments crashed",
                    message=f"{type(exc).__name__}: {exc} (OpenAI/vLLM tool_calls pass arguments as a JSON string; guard with 'is mapping' before .items())",
                    file=source_file,
                    reproducer=(
                        f"from transformers import AutoTokenizer\n"
                        f"tok = AutoTokenizer.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})\n"
                        f"msgs = [\n"
                        f"    {{'role': 'user', 'content': 'Weather in Chennai?'}},\n"
                        f"    {{'role': 'assistant', 'content': '', 'tool_calls': [{{'id': 'call_1', 'type': 'function', 'function': {{'name': 'get_weather', 'arguments': '{{\"city\": \"Chennai\"}}'}}}}]}}\n"
                        f"]\n"
                        f"tok.apply_chat_template(msgs, tokenize=False)"
                    ),
                )
            )

        tool_result_msgs = dict_call_msgs + [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "get_weather",
                "content": '{"temp_c": 31, "condition": "humid"}',
            }
        ]
        try:
            out_tr = render(tool_result_msgs, tools=SAMPLE_TOOLS, add_generation_prompt=True)
            if "31" not in out_tr:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_result_turn",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="Tool result turn (role='tool') dropped content",
                        message="Rendered output did not contain tool response payload ('31').",
                        file=source_file,
                    )
                )
            else:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.tool_result_turn",
                        suite=SUITE,
                        status=Status.PASS,
                        title="Multi-turn tool result rendering passed",
                        message="role='tool' message rendered cleanly into follow-up prompt.",
                        file=source_file,
                    )
                )
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="chat_template.tool_result_turn",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Multi-turn tool result rendering crashed",
                    message=f"{type(exc).__name__}: {exc}",
                    file=source_file,
                )
            )

        parallel_msgs = [
            {"role": "user", "content": "Weather in Chennai and Tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Chennai"}},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}},
                    },
                ],
            },
        ]
        try:
            out_par = render(parallel_msgs, tools=SAMPLE_TOOLS, add_generation_prompt=False)
            if "Chennai" not in out_par or "Tokyo" not in out_par:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.parallel_tool_calls",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="Parallel tool calls dropped one or more calls",
                        message="Rendered output did not contain both 'Chennai' and 'Tokyo'.",
                        file=source_file,
                    )
                )
            else:
                findings.append(
                    CheckFinding(
                        check_id="chat_template.parallel_tool_calls",
                        suite=SUITE,
                        status=Status.PASS,
                        title="Parallel tool calls passed",
                        message="Rendered both parallel tool calls in a single assistant turn.",
                        file=source_file,
                    )
                )
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="chat_template.parallel_tool_calls",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Parallel tool calls crashed",
                    message=f"{type(exc).__name__}: {exc}",
                    file=source_file,
                )
            )

    if "reasoning_content" in source or "thinking" in source:
        reasoning_msgs = [
            {"role": "user", "content": "Compute 17 * 23."},
            {
                "role": "assistant",
                "reasoning_content": "17 * 20 = 340, 17 * 3 = 51, total 391.",
                "thinking": "17 * 20 = 340, 17 * 3 = 51, total 391.",
                "content": "391",
            },
            {"role": "user", "content": "Now add 9."},
        ]
        try:
            out_reason = render(reasoning_msgs, add_generation_prompt=True)
            survived = "340" in out_reason
            findings.append(
                CheckFinding(
                    check_id="chat_template.reasoning_survival",
                    suite=SUITE,
                    status=Status.PASS,
                    title="Reasoning/thinking template branch rendered cleanly",
                    message=(
                        "Prior-turn reasoning_content preserved in rendered history."
                        if survived
                        else "Rendered cleanly (prior-turn reasoning_content stripped in multi-turn history, as designed by some reasoning models)."
                    ),
                    file=source_file,
                )
            )
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="chat_template.reasoning_survival",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="Reasoning/thinking template branch crashed",
                    message=f"{type(exc).__name__}: {exc}",
                    file=source_file,
                )
            )

    return findings
