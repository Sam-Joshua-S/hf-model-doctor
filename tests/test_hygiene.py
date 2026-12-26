"""Tests for the hygiene check suite."""

from __future__ import annotations

from hf_model_doctor.checks import hygiene
from hf_model_doctor.models import Status
from conftest import make_ctx


def test_hygiene_clean_repo(make_repo):
    repo = make_repo({
        "config.json": {
            "model_type": "demo",
            "auto_map": {"AutoConfig": "configuration_demo.DemoConfig"},
        },
        "configuration_demo.py": "class DemoConfig:\n    pass\n",
        "README.md": "---\nlicense: mit\ntags:\n  - demo\n---\n# Demo\n",
    })
    findings = hygiene.run(make_ctx(repo))
    statuses = {f.check_id: f.status for f in findings}
    assert statuses["hygiene.json_syntax"] == Status.PASS
    assert statuses["hygiene.python_syntax"] == Status.PASS
    assert statuses["hygiene.auto_map_targets"] == Status.PASS
    assert statuses["hygiene.referenced_files"] == Status.PASS
    assert statuses["hygiene.readme_frontmatter"] == Status.PASS


def test_hygiene_catches_invalid_json_and_python_syntax(make_repo):
    repo = make_repo({
        "config.json": "{bad json",
        "broken.py": "def foo(:\n    pass\n",
        "README.md": "---\nlicense: mit\n",
    })
    findings = hygiene.run(make_ctx(repo))
    by_id = {f.check_id: f for f in findings}
    assert by_id["hygiene.json_syntax"].status == Status.FAIL
    assert by_id["hygiene.python_syntax"].status == Status.FAIL
    assert by_id["hygiene.readme_frontmatter"].status == Status.FAIL


def test_hygiene_catches_missing_auto_map_module_and_symbol(make_repo):
    repo = make_repo({
        "config.json": {
            "model_type": "demo",
            "auto_map": {
                "AutoConfig": "missing_mod.MissingConfig",
                "AutoModel": "modeling_demo.NonExistentModel",
                "AutoTokenizer": "other-org/other-repo--tokenization_ext.ExtTok",
            },
        },
        "modeling_demo.py": "class SomethingElse:\n    pass\n",
        "README.md": "---\nlicense: mit\n---\n",
    })
    findings = hygiene.run(make_ctx(repo))
    fails = [f for f in findings if f.check_id == "hygiene.auto_map_targets" and f.status == Status.FAIL]
    assert len(fails) == 2
    assert any("missing_mod.py" in f.title for f in fails)
    assert any("NonExistentModel" in f.title for f in fails)


def test_hygiene_catches_missing_referenced_vocab_file(make_repo):
    repo = make_repo({
        "config.json": {"model_type": "gpt2"},
        "tokenizer_config.json": {"vocab_file": "vocab.json"},
        "README.md": "---\nlicense: mit\n---\n",
    })
    findings = hygiene.run(make_ctx(repo))
    fails = [f for f in findings if f.check_id == "hygiene.referenced_files" and f.status == Status.FAIL]
    assert len(fails) == 1
    assert "vocab.json" in fails[0].title
