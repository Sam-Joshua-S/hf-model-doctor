"""Tests for the transformers_compat check suite."""

from __future__ import annotations

from hf_model_doctor.checks import transformers_compat
from hf_model_doctor.models import Status
from conftest import make_ctx


GOOD_MODEL_PY = """
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel

class TinyGoodConfig(PretrainedConfig):
    model_type = "tiny_good"
    def __init__(self, vocab_size=32, hidden_size=16, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)

class TinyGoodModel(PreTrainedModel):
    config_class = TinyGoodConfig
    def __init__(self, config):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.post_init()
    def tie_weights(self, *args, **kwargs):
        return super().tie_weights(*args, **kwargs)
"""

BAD_TIE_WEIGHTS_PY = """
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel

class TinyBadTWConfig(PretrainedConfig):
    model_type = "tiny_bad_tw"
    def __init__(self, vocab_size=32, hidden_size=16, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)

class TinyBadTWModel(PreTrainedModel):
    config_class = TinyBadTWConfig
    def __init__(self, config):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
    def tie_weights(self):
        return None
"""

BROKEN_IMPORT_PY = """
from transformers.utils import nonexistent_v4_only_symbol_xyz

class BrokenImportModel:
    pass
"""


def test_transformers_compat_passes_clean_model(make_repo):
    repo = make_repo(
        {
            "config.json": {
                "model_type": "tiny_good",
                "vocab_size": 32,
                "hidden_size": 16,
                "auto_map": {
                    "AutoConfig": "modeling_good.TinyGoodConfig",
                    "AutoModel": "modeling_good.TinyGoodModel",
                },
            },
            "modeling_good.py": GOOD_MODEL_PY,
        },
        name="good_model",
    )
    findings = transformers_compat.run(make_ctx(repo, trust_remote_code=True, transformers_version="5.0.0"))
    assert all(f.status == Status.PASS for f in findings)
    ids = {f.check_id for f in findings}
    assert "transformers_compat.auto_map_imports" in ids
    assert "transformers_compat.tie_weights_signature" in ids
    assert "transformers_compat.meta_init" in ids


def test_transformers_compat_catches_tie_weights_v5_break(make_repo):
    repo = make_repo(
        {
            "config.json": {
                "model_type": "tiny_bad_tw",
                "vocab_size": 32,
                "hidden_size": 16,
                "auto_map": {
                    "AutoConfig": "modeling_bad_tw.TinyBadTWConfig",
                    "AutoModel": "modeling_bad_tw.TinyBadTWModel",
                },
            },
            "modeling_bad_tw.py": BAD_TIE_WEIGHTS_PY,
        },
        name="bad_tw_model",
    )
    findings = transformers_compat.run(make_ctx(repo, trust_remote_code=True, transformers_version="5.0.0"))
    by_id = {f.check_id: f for f in findings}
    assert by_id["transformers_compat.tie_weights_signature"].status == Status.FAIL
    assert by_id["transformers_compat.meta_init"].status == Status.FAIL


def test_transformers_compat_catches_removed_import(make_repo):
    repo = make_repo(
        {
            "config.json": {
                "model_type": "broken_imp",
                "auto_map": {"AutoModel": "modeling_broken_imp.BrokenImportModel"},
            },
            "modeling_broken_imp.py": BROKEN_IMPORT_PY,
        },
        name="broken_imp_model",
    )
    findings = transformers_compat.run(make_ctx(repo, trust_remote_code=True, transformers_version="5.0.0"))
    assert any(f.check_id == "transformers_compat.auto_map_imports" and f.status == Status.FAIL for f in findings)
