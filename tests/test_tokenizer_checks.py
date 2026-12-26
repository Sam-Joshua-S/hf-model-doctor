"""Tests for the tokenizer check suite."""

from __future__ import annotations

import numpy as np
import torch

from hf_model_doctor.checks import tokenizer_checks
from hf_model_doctor.models import Status
from conftest import make_ctx


class _GoodFakeTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"

    def _tok_ids(self, text: str) -> list[int]:
        return [1 + (ord(ch) % 50) for ch in text]

    def __call__(self, text, padding=False, truncation=False, max_length=None, return_tensors=None, **kwargs):
        is_batch = isinstance(text, list)
        texts = text if is_batch else [text]
        seqs = [self._tok_ids(t) for t in texts]
        if truncation and max_length is not None:
            seqs = [s[:max_length] for s in seqs]
        masks = [[1] * len(s) for s in seqs]
        if padding and is_batch:
            max_l = max(len(s) for s in seqs)
            for s, m in zip(seqs, masks):
                pad_n = max_l - len(s)
                s.extend([0] * pad_n)
                m.extend([0] * pad_n)
        if not is_batch and return_tensors is None:
            return {"input_ids": seqs[0], "attention_mask": masks[0]}
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(seqs, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}
        if return_tensors == "np":
            return {"input_ids": np.array(seqs, dtype=np.int64), "attention_mask": np.array(masks, dtype=np.int64)}
        return {"input_ids": seqs, "attention_mask": masks}

    def encode(self, text: str, return_tensors=None, **kwargs):
        ids = self._tok_ids(text)
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids


class _BrokenVoxStyleTokenizer(_GoodFakeTokenizer):
    """Mirrors openbmb/VoxCPM2 PR #21: return_tensors skips CJK splitting, breaks padding & truncation."""

    def __call__(self, text, padding=False, truncation=False, max_length=None, return_tensors=None, **kwargs):
        if return_tensors in ("pt", "np") and isinstance(text, str) and any(ord(c) > 127 for c in text):
            # Skips splitting CJK characters -> wrong IDs!
            ids = [99, 98]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, 2), dtype=torch.long)}
            return {"input_ids": np.array([ids]), "attention_mask": np.ones((1, 2), dtype=np.int64)}
        if padding and isinstance(text, list):
            # Broken padding: unequal lengths!
            return {"input_ids": [[1, 2], [1, 2, 3, 4]], "attention_mask": [[1, 1], [1, 1, 1, 1]]}
        if truncation and max_length is not None:
            # Ignores max_length!
            return {"input_ids": [1, 2, 3, 4, 5, 6, 7, 8], "attention_mask": [1] * 8}
        return super().__call__(text, padding=padding, truncation=truncation, max_length=max_length, return_tensors=return_tensors)

    def encode(self, text: str, return_tensors=None, **kwargs):
        # Returns list even when return_tensors="pt"!
        return self._tok_ids(text)


def test_tokenizer_checks_pass_on_good_tokenizer():
    tok = _GoodFakeTokenizer()
    f1 = tokenizer_checks._check_return_tensors_consistency(tok, "demo/good", False)
    f2 = tokenizer_checks._check_batched_padding(tok, "demo/good", False)
    f3 = tokenizer_checks._check_truncation(tok, "demo/good", False)
    assert all(f.status == Status.PASS for f in f1 + f2 + f3)


def test_tokenizer_checks_catch_vox_style_bugs():
    tok = _BrokenVoxStyleTokenizer()
    f1 = tokenizer_checks._check_return_tensors_consistency(tok, "demo/broken", True)
    f2 = tokenizer_checks._check_batched_padding(tok, "demo/broken", True)
    f3 = tokenizer_checks._check_truncation(tok, "demo/broken", True)
    assert f1[0].status == Status.FAIL
    assert "CJK" in f1[0].message
    assert f2[0].status == Status.FAIL
    assert f3[0].status == Status.FAIL


def test_tokenizer_skips_when_no_tokenizer_files(make_repo):
    repo = make_repo({"config.json": {"model_type": "demo"}}, name="no_tok")
    findings = tokenizer_checks.run(make_ctx(repo))
    assert findings[0].status == Status.SKIP
