"""Tests for the chat_template check suite."""

from __future__ import annotations

from hf_model_doctor.checks import chat_template
from hf_model_doctor.models import Status
from conftest import make_ctx


GOOD_TOOL_TEMPLATE = """
{%- if tools -%}
<tools>{{ tools | tojson }}</tools>
{%- endif -%}
{%- for m in messages -%}
<|{{ m.role }}|>
{%- if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif -%}
{{ m.content or '' }}
{%- if m.tool_calls -%}
{%- for tc in m.tool_calls -%}
<tool_call>{{ tc.function.name }}({% if tc.function.arguments is mapping %}{{ tc.function.arguments | tojson }}{% else %}{{ tc.function.arguments }}{% endif %})</tool_call>
{%- endfor -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}
"""

BROKEN_STRING_ARGS_TEMPLATE = """
{%- if tools -%}<tools>{{ tools | tojson }}</tools>{%- endif -%}
{%- for m in messages -%}
<|{{ m.role }}|>{{ m.content or '' }}
{%- if m.tool_calls -%}
{%- for tc in m.tool_calls -%}
<tool_call>{{ tc.function.name }}({% for k, v in tc.function.arguments.items() %}{{ k }}={{ v }}{% endfor %})</tool_call>
{%- endfor -%}
{%- endif -%}
{%- endfor -%}
"""

SIMPLE_NO_TOOLS_TEMPLATE = """
{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{%- endfor -%}
"""


def test_chat_template_passes_all_checks(make_repo):
    repo = make_repo({"chat_template.jinja": GOOD_TOOL_TEMPLATE}, name="good_ct")
    findings = chat_template.run(make_ctx(repo))
    assert all(f.status == Status.PASS for f in findings)
    ids = {f.check_id for f in findings}
    assert "chat_template.basic_render" in ids
    assert "chat_template.tool_definition" in ids
    assert "chat_template.tool_call_dict_args" in ids
    assert "chat_template.tool_call_string_args" in ids
    assert "chat_template.tool_result_turn" in ids
    assert "chat_template.parallel_tool_calls" in ids
    assert "chat_template.reasoning_survival" in ids


def test_chat_template_catches_stringified_json_args_crash(make_repo):
    repo = make_repo({"chat_template.jinja": BROKEN_STRING_ARGS_TEMPLATE}, name="bad_str_args")
    findings = chat_template.run(make_ctx(repo))
    by_id = {f.check_id: f for f in findings}
    assert by_id["chat_template.tool_call_dict_args"].status == Status.PASS
    assert by_id["chat_template.tool_call_string_args"].status == Status.FAIL
    assert "items" in by_id["chat_template.tool_call_string_args"].message


def test_chat_template_catches_jinja_syntax_error(make_repo):
    repo = make_repo({"chat_template.jinja": "{% if unclosed"}, name="bad_syntax")
    findings = chat_template.run(make_ctx(repo))
    assert findings[0].check_id == "chat_template.syntax"
    assert findings[0].status == Status.FAIL


def test_chat_template_skips_tool_checks_when_no_tools(make_repo):
    repo = make_repo({"tokenizer_config.json": {"chat_template": SIMPLE_NO_TOOLS_TEMPLATE}}, name="no_tools_ct")
    findings = chat_template.run(make_ctx(repo))
    by_id = {f.check_id: f for f in findings}
    assert by_id["chat_template.basic_render"].status == Status.PASS
    assert by_id["chat_template.tool_calling"].status == Status.SKIP
