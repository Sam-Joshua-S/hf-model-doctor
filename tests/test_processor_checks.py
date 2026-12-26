"""Tests for the processor check suite."""

from __future__ import annotations

import numpy as np
import torch

from hf_model_doctor.checks import processor_checks
from hf_model_doctor.models import Status
from conftest import make_ctx


class _GoodTextProcessor:
    def __call__(self, text=None, max_length=None, return_tensors=None, **kwargs):
        items = [text] if isinstance(text, str) else list(text)
        ids = [[1, 2, 3][:max_length] for _ in items]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(ids, dtype=torch.long)}
        return {"input_ids": ids}


class _BrokenTextProcessor:
    """Mirrors nvidia/llama-nemotron-rerank-vl-1b-v2 PR #19: splits str into chars & drops return_tensors."""

    def __call__(self, text=None, **kwargs):
        # Iterates over str directly -> splits "hello world" into 11 chars!
        items = list(text)
        return {"input_ids": [[1, 2] for _ in items]}


class _GoodImageProcessor:
    def __call__(self, images=None, return_tensors=None):
        return {"pixel_values": torch.zeros((1, 3, 64, 64))}


class _BrokenSingleImageProcessor:
    def __call__(self, images=None, return_tensors=None):
        if not isinstance(images, list):
            raise TypeError("Expected list of PIL.Image")
        return {"pixel_values": torch.zeros((len(images), 3, 64, 64))}


class _GoodVideoProcessor:
    def __call__(self, videos=None, return_tensors=None):
        return {"pixel_values_videos": torch.zeros((1, 4, 3, 64, 64))}


class _BrokenVideoProcessor:
    """Mirrors MiniMaxAI/MiniMax-M3.1-Flash PR #30."""

    def _preprocess(self, videos, do_convert_rgb):
        return videos

    def __call__(self, videos=None, return_tensors=None):
        return self._preprocess(videos)


class _GoodAudioProcessor:
    sampling_rate = 16000

    def __call__(self, audio, sampling_rate=16000):
        if isinstance(audio, dict):
            arr = audio["array"]
        elif isinstance(audio, tuple):
            arr = audio[0]
        else:
            arr = audio
        assert isinstance(arr, np.ndarray)
        return {"input_features": arr}


class _BrokenAudioProcessor:
    """Mirrors Edge0/Audio8-TTS-Realistic-Air PR #5."""

    sampling_rate = 16000

    def __call__(self, audio, sampling_rate=16000):
        if not isinstance(audio, np.ndarray):
            raise TypeError("Audio must be a numpy ndarray")
        return {"input_features": audio}


def test_processor_text_good_and_broken():
    good = processor_checks._check_text_single_vs_batch(_GoodTextProcessor(), "demo/good", False)
    assert good[0].status == Status.PASS

    bad = processor_checks._check_text_single_vs_batch(_BrokenTextProcessor(), "demo/bad", True)
    assert bad[0].status == Status.FAIL
    assert "character items" in bad[0].message


def test_processor_image_good_and_broken():
    good = processor_checks._check_image_single_vs_batch(_GoodImageProcessor(), "demo/good", False)
    assert good[0].status == Status.PASS

    bad = processor_checks._check_image_single_vs_batch(_BrokenSingleImageProcessor(), "demo/bad", True)
    assert bad[0].status == Status.FAIL


def test_processor_video_good_and_broken():
    good = processor_checks._check_video_processor(_GoodVideoProcessor(), "demo/good", False)
    assert good[0].status == Status.PASS

    bad = processor_checks._check_video_processor(_BrokenVideoProcessor(), "demo/bad", True)
    assert bad[0].status == Status.FAIL
    assert "do_convert_rgb" in bad[0].message


def test_processor_audio_good_and_broken():
    good = processor_checks._check_audio_processor(_GoodAudioProcessor(), "demo/good", False)
    assert good[0].status == Status.PASS

    bad = processor_checks._check_audio_processor(_BrokenAudioProcessor(), "demo/bad", True)
    assert bad[0].status == Status.WARN
    assert "dict" in bad[0].message


def test_processor_skips_for_text_only_model(make_repo):
    repo = make_repo({"config.json": {"model_type": "qwen2"}}, name="text_only")
    findings = processor_checks.run(make_ctx(repo))
    assert findings[0].status == Status.SKIP
