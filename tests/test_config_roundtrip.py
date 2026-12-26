"""Tests for the config_roundtrip check suite."""

from __future__ import annotations

from hf_model_doctor.checks import config_roundtrip
from hf_model_doctor.models import Status
from conftest import make_ctx


CLEAN_CONFIG_PY = """
from transformers import PretrainedConfig

class CleanDemoConfig(PretrainedConfig):
    model_type = "clean_demo"

    def __init__(self, hidden_size=256, num_layers=4, **kwargs):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        super().__init__(**kwargs)
"""

DRIFTING_CONFIG_PY = """
from transformers import PretrainedConfig

class DriftingDemoConfig(PretrainedConfig):
    model_type = "drifting_demo"

    def __init__(self, variant="base", embed_dim=768, **kwargs):
        # Classic bug: overwrites embed_dim from variant default instead of keeping saved value
        if variant == "large":
            self.embed_dim = 1024
        else:
            self.embed_dim = 768
        self.variant = "base"  # silently downgrades on save/reload!
        super().__init__(**kwargs)
"""


def test_config_roundtrip_passes_on_clean_custom_config(make_repo):
    repo = make_repo(
        {
            "config.json": {
                "model_type": "clean_demo",
                "hidden_size": 512,
                "num_layers": 6,
                "auto_map": {"AutoConfig": "configuration_clean.CleanDemoConfig"},
            },
            "configuration_clean.py": CLEAN_CONFIG_PY,
        },
        name="clean_cfg",
    )
    findings = config_roundtrip.run(make_ctx(repo, trust_remote_code=True))
    assert all(f.status == Status.PASS for f in findings)
    assert len(findings) == 2


def test_config_roundtrip_catches_silent_downgrade(make_repo):
    repo = make_repo(
        {
            "config.json": {
                "model_type": "drifting_demo",
                "variant": "large",
                "embed_dim": 1024,
                "auto_map": {"AutoConfig": "configuration_drift.DriftingDemoConfig"},
            },
            "configuration_drift.py": DRIFTING_CONFIG_PY,
        },
        name="drift_cfg",
    )
    findings = config_roundtrip.run(make_ctx(repo, trust_remote_code=True))
    by_id = {f.check_id: f for f in findings}
    assert by_id["config_roundtrip.save_load_drift"].status == Status.FAIL
    assert "embed_dim: 1024 -> 768" in by_id["config_roundtrip.save_load_drift"].message
    assert by_id["config_roundtrip.dict_roundtrip"].status == Status.FAIL


def test_config_roundtrip_skips_when_trust_remote_code_false(make_repo):
    repo = make_repo(
        {
            "config.json": {
                "model_type": "clean_demo",
                "auto_map": {"AutoConfig": "configuration_clean.CleanDemoConfig"},
            },
            "configuration_clean.py": CLEAN_CONFIG_PY,
        },
        name="skip_cfg",
    )
    findings = config_roundtrip.run(make_ctx(repo, trust_remote_code=False))
    assert len(findings) == 1
    assert findings[0].status == Status.SKIP
