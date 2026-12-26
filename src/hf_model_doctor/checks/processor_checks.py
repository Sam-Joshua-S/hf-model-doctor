"""Processor checks: single vs batch text/image, kwargs forwarding, video preprocessing, and audio formats."""

from __future__ import annotations

import inspect
import json
from typing import Any

from hf_model_doctor.models import CheckContext, CheckFinding, Status

SUITE = "processor"

PROCESSOR_CONFIG_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)


def _load_json_safe(path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _detect_processor_capabilities(ctx: CheckContext) -> dict[str, bool]:
    """Inspect config files to decide which processor checks apply."""
    proc_cfg = _load_json_safe(ctx.repo_dir / "processor_config.json")
    pre_cfg = _load_json_safe(ctx.repo_dir / "preprocessor_config.json")
    vid_cfg = _load_json_safe(ctx.repo_dir / "video_preprocessor_config.json")
    feat_cfg = _load_json_safe(ctx.repo_dir / "feature_extractor_config.json")
    main_cfg = _load_json_safe(ctx.repo_dir / "config.json")

    all_auto_maps: dict[str, Any] = {}
    for d in (main_cfg, proc_cfg, pre_cfg, vid_cfg, feat_cfg):
        am = d.get("auto_map")
        if isinstance(am, dict):
            all_auto_maps.update(am)

    pre_cls = str(pre_cfg.get("image_processor_type") or pre_cfg.get("feature_extractor_type") or pre_cfg.get("processor_class") or "")
    vid_cls = str(vid_cfg.get("video_processor_type") or "")

    has_any = any((ctx.repo_dir / f).exists() for f in PROCESSOR_CONFIG_FILES) or any(
        k in all_auto_maps
        for k in ("AutoProcessor", "AutoImageProcessor", "AutoVideoProcessor", "AutoFeatureExtractor")
    )
    has_custom = any(
        k in all_auto_maps
        for k in ("AutoProcessor", "AutoImageProcessor", "AutoVideoProcessor", "AutoFeatureExtractor")
    )
    has_processor = (ctx.repo_dir / "processor_config.json").exists() or "AutoProcessor" in all_auto_maps
    has_image = (
        "AutoImageProcessor" in all_auto_maps
        or "image" in pre_cls.lower()
        or "vision" in pre_cls.lower()
        or "image_processor" in proc_cfg
    )
    has_video = (
        (ctx.repo_dir / "video_preprocessor_config.json").exists()
        or "AutoVideoProcessor" in all_auto_maps
        or "video" in vid_cls.lower()
        or "video_processor" in proc_cfg
    )
    has_audio = (
        (ctx.repo_dir / "feature_extractor_config.json").exists()
        or "AutoFeatureExtractor" in all_auto_maps
        or any(tok in pre_cls.lower() for tok in ("audio", "whisper", "wav2vec", "speech", "tts", "encodec", "clap", "ast", "hubert"))
        or "feature_extractor" in proc_cfg
    )

    return {
        "has_any": has_any,
        "has_custom": has_custom,
        "has_processor": has_processor,
        "has_image": has_image,
        "has_video": has_video,
        "has_audio": has_audio,
    }


def _batch_size_of(out: Any) -> int | None:
    if isinstance(out, dict) or hasattr(out, "keys"):
        for key in ("input_ids", "pixel_values", "input_features", "input_values"):
            if key in out:
                val = out[key]
                if hasattr(val, "shape") and len(val.shape) >= 2:
                    return int(val.shape[0])
                if isinstance(val, list):
                    if val and isinstance(val[0], list):
                        return len(val)
                    return 1
    return None


def _check_text_single_vs_batch(proc: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    try:
        sig = inspect.signature(proc.__call__)
    except Exception:
        return []

    params = sig.parameters
    text_param = None
    for candidate in ("text", "texts", "queries", "prompt"):
        if candidate in params:
            text_param = candidate
            break
    if text_param is None:
        return []

    sample = "hello world"
    issues: list[str] = []

    try:
        batch_out = proc(**{text_param: [sample]})
    except Exception:
        return []

    try:
        single_out = proc(**{text_param: sample})
        bs_single = _batch_size_of(single_out)
        bs_batch = _batch_size_of(batch_out)
        if bs_single is not None and bs_single == len(sample) and bs_batch == 1:
            issues.append(
                f"Passing single str {text_param}={sample!r} split into {bs_single} character items instead of batch size 1"
            )
    except Exception as exc:
        issues.append(f"Single str {text_param}={sample!r} crashed while list worked: {type(exc).__name__}: {exc}")

    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        try:
            kw_out = proc(**{text_param: [sample], "max_length": 8, "return_tensors": "pt"})
            if isinstance(kw_out, dict) or hasattr(kw_out, "keys"):
                if "input_ids" in kw_out and not hasattr(kw_out["input_ids"], "shape"):
                    issues.append(
                        f"return_tensors='pt' was ignored/dropped (got {type(kw_out['input_ids']).__name__} instead of Tensor)"
                    )
        except TypeError as exc:
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                issues.append(f"Top-level kwargs (max_length/return_tensors) raised TypeError: {exc}")
        except Exception as exc:
            issues.append(f"Top-level kwargs (max_length/return_tensors) failed: {type(exc).__name__}: {exc}")

    if issues:
        return [
            CheckFinding(
                check_id="processor.text_single_vs_batch",
                suite=SUITE,
                status=Status.FAIL,
                title="Processor single-string / kwargs handling bug",
                message="; ".join(issues[:3]),
                details={"issues": issues},
                reproducer=(
                    f"from transformers import AutoProcessor\n"
                    f"proc = AutoProcessor.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"proc({text_param}={sample!r}, max_length=8, return_tensors='pt')"
                ),
            )
        ]

    return [
        CheckFinding(
            check_id="processor.text_single_vs_batch",
            suite=SUITE,
            status=Status.PASS,
            title="Processor single vs batch text & kwargs passed",
            message=f"Single string, batched list, and kwargs forwarding worked on {type(proc).__name__}.",
        )
    ]


def _check_image_single_vs_batch(img_proc: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    try:
        from PIL import Image
    except ImportError:
        return [
            CheckFinding(
                check_id="processor.image_single_vs_batch",
                suite=SUITE,
                status=Status.SKIP,
                title="Pillow not installed; skipping image processor check",
                message="Install pillow to run synthetic image processor tests.",
            )
        ]

    img = Image.new("RGB", (64, 64), color=(128, 64, 32))
    try:
        import torch  # noqa: F401
        rt_kwargs: dict[str, Any] = {"return_tensors": "pt"}
    except ImportError:
        rt_kwargs = {}

    try:
        img_proc(images=[img], **rt_kwargs)
        use_kw = True
    except TypeError:
        try:
            img_proc([img], **rt_kwargs)
            use_kw = False
        except Exception as exc:
            return [
                CheckFinding(
                    check_id="processor.image_single_vs_batch",
                    suite=SUITE,
                    status=Status.FAIL,
                    title=f"{type(img_proc).__name__} failed on synthetic PIL image batch",
                    message=f"{type(exc).__name__}: {exc}",
                    reproducer=(
                        f"from PIL import Image\n"
                        f"from transformers import AutoImageProcessor\n"
                        f"p = AutoImageProcessor.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                        f"p([Image.new('RGB', (64, 64))])"
                    ),
                )
            ]
    except Exception as exc:
        return [
            CheckFinding(
                check_id="processor.image_single_vs_batch",
                suite=SUITE,
                status=Status.FAIL,
                title=f"{type(img_proc).__name__} failed on synthetic PIL image batch",
                message=f"{type(exc).__name__}: {exc}",
                reproducer=(
                    f"from PIL import Image\n"
                    f"from transformers import AutoImageProcessor\n"
                    f"p = AutoImageProcessor.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"p(images=[Image.new('RGB', (64, 64))])"
                ),
            )
        ]

    try:
        if use_kw:
            img_proc(images=img, **rt_kwargs)
        else:
            img_proc(img, **rt_kwargs)
    except Exception as exc:
        return [
            CheckFinding(
                check_id="processor.image_single_vs_batch",
                suite=SUITE,
                status=Status.FAIL,
                title=f"{type(img_proc).__name__} crashes on single PIL.Image",
                message=f"List [img] succeeded, but single PIL.Image raised {type(exc).__name__}: {exc}",
                reproducer=(
                    f"from PIL import Image\n"
                    f"from transformers import AutoImageProcessor\n"
                    f"p = AutoImageProcessor.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"p(images=Image.new('RGB', (64, 64)))"
                ),
            )
        ]

    return [
        CheckFinding(
            check_id="processor.image_single_vs_batch",
            suite=SUITE,
            status=Status.PASS,
            title="Image processor single & batch PIL.Image passed",
            message=f"{type(img_proc).__name__} handled both single PIL.Image and list[PIL.Image].",
        )
    ]


def _check_video_processor(vid_proc: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    try:
        import numpy as np
    except ImportError:
        return [
            CheckFinding(
                check_id="processor.video_preprocess",
                suite=SUITE,
                status=Status.SKIP,
                title="numpy not installed; skipping video processor check",
                message="Install numpy to test synthetic 4-frame video preprocessing.",
            )
        ]

    video = np.zeros((4, 3, 64, 64), dtype=np.uint8)
    try:
        import torch  # noqa: F401
        rt_kwargs: dict[str, Any] = {"return_tensors": "pt"}
    except ImportError:
        rt_kwargs = {}

    last_exc: Exception | None = None
    for call in (
        lambda: vid_proc(videos=video, **rt_kwargs),
        lambda: vid_proc(videos=[video], **rt_kwargs),
        lambda: vid_proc([video], **rt_kwargs),
    ):
        try:
            call()
            return [
                CheckFinding(
                    check_id="processor.video_preprocess",
                    suite=SUITE,
                    status=Status.PASS,
                    title="Video processor preprocessing passed",
                    message=f"{type(vid_proc).__name__} processed synthetic 4-frame (4, 3, 64, 64) video cleanly.",
                )
            ]
        except Exception as exc:
            last_exc = exc

    return [
        CheckFinding(
            check_id="processor.video_preprocess",
            suite=SUITE,
            status=Status.FAIL,
            title=f"{type(vid_proc).__name__} crashed on synthetic 4-frame video",
            message=f"{type(last_exc).__name__}: {last_exc}",
            reproducer=(
                f"import numpy as np\n"
                f"from transformers import AutoVideoProcessor\n"
                f"vp = AutoVideoProcessor.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                f"vp(videos=np.zeros((4, 3, 64, 64), dtype=np.uint8), return_tensors='pt')"
            ),
        )
    ]


def _check_audio_processor(audio_proc: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    try:
        import numpy as np
    except ImportError:
        return [
            CheckFinding(
                check_id="processor.audio_input_formats",
                suite=SUITE,
                status=Status.SKIP,
                title="numpy not installed; skipping audio processor check",
                message="Install numpy to test synthetic audio input formats.",
            )
        ]

    sr = getattr(audio_proc, "sampling_rate", 16000) or 16000
    arr = np.zeros(int(sr), dtype=np.float32)

    base_worked = False
    base_kw = None
    for kw in (None, "audio", "audios", "raw_speech"):
        try:
            if kw is None:
                audio_proc(arr, sampling_rate=sr)
            else:
                audio_proc(**{kw: arr, "sampling_rate": sr})
            base_worked = True
            base_kw = kw
            break
        except TypeError:
            try:
                if kw is None:
                    audio_proc(arr)
                else:
                    audio_proc(**{kw: arr})
                base_worked = True
                base_kw = kw
                break
            except Exception:
                continue
        except Exception:
            continue

    if not base_worked:
        return [
            CheckFinding(
                check_id="processor.audio_input_formats",
                suite=SUITE,
                status=Status.SKIP,
                title=f"Skipped audio format check for {type(audio_proc).__name__}",
                message="Processor did not accept a standard 1D waveform directly (may require additional modality inputs).",
            )
        ]

    issues: list[str] = []
    for fmt_name, sample in (
        ("dict {'array', 'sampling_rate'}", {"array": arr, "sampling_rate": sr}),
        ("tuple (array, sampling_rate)", (arr, sr)),
    ):
        try:
            if base_kw is None:
                audio_proc(sample)
            else:
                audio_proc(**{base_kw: sample})
        except Exception as exc:
            issues.append(f"{fmt_name} raised {type(exc).__name__}: {exc}")

    if issues:
        return [
            CheckFinding(
                check_id="processor.audio_input_formats",
                suite=SUITE,
                status=Status.WARN,
                title=f"{type(audio_proc).__name__} rejected standard dict/tuple audio inputs",
                message="; ".join(issues),
                details={"issues": issues},
                reproducer=(
                    f"import numpy as np\n"
                    f"from transformers import AutoFeatureExtractor\n"
                    f"fe = AutoFeatureExtractor.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"fe({{'array': np.zeros({sr}, dtype=np.float32), 'sampling_rate': {sr}}})"
                ),
            )
        ]

    return [
        CheckFinding(
            check_id="processor.audio_input_formats",
            suite=SUITE,
            status=Status.PASS,
            title="Audio input formats passed",
            message=f"{type(audio_proc).__name__} accepted 1D ndarray, HF audio dict, and (array, sr) tuple.",
        )
    ]


def run(ctx: CheckContext) -> list[CheckFinding]:
    caps = _detect_processor_capabilities(ctx)
    if not caps["has_any"]:
        return [
            CheckFinding(
                check_id="processor.detect",
                suite=SUITE,
                status=Status.SKIP,
                title="No processor / feature extractor config found",
                message="Skipped processor checks (text-only model without processor_config.json or preprocessor_config.json).",
            )
        ]

    if caps["has_custom"] and not ctx.trust_remote_code:
        return [
            CheckFinding(
                check_id="processor.detect",
                suite=SUITE,
                status=Status.SKIP,
                title="Custom processor requires --trust-remote-code",
                message="Processor config declares custom auto_map; re-run with --trust-remote-code.",
            )
        ]

    from transformers import AutoFeatureExtractor, AutoImageProcessor, AutoProcessor

    findings: list[CheckFinding] = []
    proc = None
    if caps["has_processor"]:
        try:
            proc = AutoProcessor.from_pretrained(str(ctx.repo_dir), trust_remote_code=ctx.trust_remote_code)
            findings.extend(_check_text_single_vs_batch(proc, ctx.target, ctx.trust_remote_code))
        except Exception as exc:
            findings.append(
                CheckFinding(
                    check_id="processor.load",
                    suite=SUITE,
                    status=Status.FAIL,
                    title="AutoProcessor.from_pretrained() failed",
                    message=f"{type(exc).__name__}: {exc}",
                    file="processor_config.json",
                    reproducer=(
                        f"from transformers import AutoProcessor\n"
                        f"AutoProcessor.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})"
                    ),
                )
            )

    if caps["has_image"]:
        img_proc = getattr(proc, "image_processor", None) if proc is not None else None
        if img_proc is None:
            try:
                img_proc = AutoImageProcessor.from_pretrained(str(ctx.repo_dir), trust_remote_code=ctx.trust_remote_code)
            except Exception as exc:
                findings.append(
                    CheckFinding(
                        check_id="processor.image_load",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="AutoImageProcessor.from_pretrained() failed",
                        message=f"{type(exc).__name__}: {exc}",
                        file="preprocessor_config.json",
                    )
                )
        if img_proc is not None:
            findings.extend(_check_image_single_vs_batch(img_proc, ctx.target, ctx.trust_remote_code))

    if caps["has_video"]:
        vid_proc = getattr(proc, "video_processor", None) if proc is not None else None
        if vid_proc is None:
            try:
                from transformers import AutoVideoProcessor

                vid_proc = AutoVideoProcessor.from_pretrained(str(ctx.repo_dir), trust_remote_code=ctx.trust_remote_code)
            except Exception as exc:
                findings.append(
                    CheckFinding(
                        check_id="processor.video_load",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="AutoVideoProcessor.from_pretrained() failed",
                        message=f"{type(exc).__name__}: {exc}",
                        file="video_preprocessor_config.json",
                    )
                )
        if vid_proc is not None:
            findings.extend(_check_video_processor(vid_proc, ctx.target, ctx.trust_remote_code))

    if caps["has_audio"]:
        audio_proc = getattr(proc, "feature_extractor", None) if proc is not None else None
        if audio_proc is None:
            try:
                audio_proc = AutoFeatureExtractor.from_pretrained(str(ctx.repo_dir), trust_remote_code=ctx.trust_remote_code)
            except Exception as exc:
                findings.append(
                    CheckFinding(
                        check_id="processor.audio_load",
                        suite=SUITE,
                        status=Status.FAIL,
                        title="AutoFeatureExtractor.from_pretrained() failed",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )
        if audio_proc is not None:
            findings.extend(_check_audio_processor(audio_proc, ctx.target, ctx.trust_remote_code))

    if not findings:
        findings.append(
            CheckFinding(
                check_id="processor.detect",
                suite=SUITE,
                status=Status.SKIP,
                title="No applicable processor checks triggered",
                message="Processor config was present but no text/image/video/audio sub-checks matched.",
            )
        )

    return findings
