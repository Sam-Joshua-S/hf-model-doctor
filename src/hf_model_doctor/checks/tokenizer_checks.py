"""Tokenizer consistency checks: return_tensors parity (EN + CJK), encode parity, batched padding, and truncation."""

from __future__ import annotations

import json
from typing import Any

from hf_model_doctor.models import CheckContext, CheckFinding, Status

SUITE = "tokenizer"

TOKENIZER_MARKERS = (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "vocab.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
)

EN_SAMPLE = "Hello world, testing tokenizer consistency across backends."
CJK_SAMPLE = "你好世界，测试中文分词在不同返回格式下的一致性。"


def _has_tokenizer_files(ctx: CheckContext) -> bool:
    return any((ctx.repo_dir / name).exists() for name in TOKENIZER_MARKERS)


def _has_custom_tokenizer(ctx: CheckContext) -> bool:
    tok_cfg_path = ctx.repo_dir / "tokenizer_config.json"
    if not tok_cfg_path.exists():
        return False
    try:
        data = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and isinstance(data.get("auto_map"), dict) and bool(data["auto_map"])
    except Exception:
        return False


def _extract_1d_ids(val: Any) -> tuple[list[int] | None, str | None]:
    """Normalize 1D list or (1, N) / (N,) tensor/ndarray to a Python list of ints."""
    if isinstance(val, list):
        if val and isinstance(val[0], list):
            if len(val) != 1:
                return None, f"expected batch size 1, got {len(val)}"
            return [int(x) for x in val[0]], None
        return [int(x) for x in val], None

    if hasattr(val, "tolist") and hasattr(val, "shape"):
        shape = tuple(val.shape)
        if len(shape) == 2 and shape[0] == 1:
            return [int(x) for x in val[0].tolist()], None
        if len(shape) == 1:
            return [int(x) for x in val.tolist()], None
        return None, f"unexpected tensor shape {shape}"

    return None, f"unexpected return type {type(val).__name__}"


def _check_return_tensors_consistency(tok: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    try:
        import numpy  # noqa: F401
        has_numpy = True
    except ImportError:
        has_numpy = False

    if not has_torch and not has_numpy:
        return [
            CheckFinding(
                check_id="tokenizer.return_tensors_consistency",
                suite=SUITE,
                status=Status.SKIP,
                title="Neither torch nor numpy installed",
                message="Install torch or numpy to test return_tensors parity.",
            )
        ]

    mismatches: list[str] = []
    repro_text = EN_SAMPLE
    repro_backend = "pt" if has_torch else "np"

    for label, text in (("EN", EN_SAMPLE), ("CJK", CJK_SAMPLE)):
        try:
            base_out = tok(text)
            base_ids, err = _extract_1d_ids(base_out["input_ids"])
            if err or base_ids is None:
                mismatches.append(f"{label} base call: {err}")
                repro_text = text
                continue
        except Exception as exc:
            mismatches.append(f"{label} base call crashed: {type(exc).__name__}: {exc}")
            repro_text = text
            continue

        for backend, available in (("pt", has_torch), ("np", has_numpy)):
            if not available:
                continue
            try:
                rt_out = tok(text, return_tensors=backend)
                rt_ids, err = _extract_1d_ids(rt_out["input_ids"])
                if err or rt_ids is None:
                    mismatches.append(f"{label} return_tensors={backend!r}: {err}")
                    repro_text = text
                    repro_backend = backend
                elif rt_ids != base_ids:
                    mismatches.append(
                        f"{label} return_tensors={backend!r} IDs differ from list output "
                        f"(len {len(rt_ids)} vs {len(base_ids)}: {rt_ids[:6]} vs {base_ids[:6]})"
                    )
                    repro_text = text
                    repro_backend = backend
            except Exception as exc:
                mismatches.append(f"{label} return_tensors={backend!r} crashed: {type(exc).__name__}: {exc}")
                repro_text = text
                repro_backend = backend

        if has_torch:
            try:
                enc_list = tok.encode(text)
                enc_pt = tok.encode(text, return_tensors="pt")
                if not hasattr(enc_pt, "shape"):
                    mismatches.append(
                        f"{label} encode(return_tensors='pt') returned {type(enc_pt).__name__} instead of Tensor"
                    )
                    repro_text = text
                    repro_backend = "pt"
                else:
                    enc_pt_ids, err = _extract_1d_ids(enc_pt)
                    if err or enc_pt_ids is None:
                        mismatches.append(f"{label} encode(return_tensors='pt'): {err}")
                        repro_text = text
                    elif enc_pt_ids != list(enc_list):
                        mismatches.append(
                            f"{label} encode(return_tensors='pt') IDs differ from encode() "
                            f"(len {len(enc_pt_ids)} vs {len(enc_list)})"
                        )
                        repro_text = text
            except Exception as exc:
                mismatches.append(f"{label} encode(return_tensors='pt') crashed: {type(exc).__name__}: {exc}")
                repro_text = text

    if mismatches:
        return [
            CheckFinding(
                check_id="tokenizer.return_tensors_consistency",
                suite=SUITE,
                status=Status.FAIL,
                title="Tokenizer output differs across return_tensors modes",
                message="; ".join(mismatches[:4]) + (f" (+{len(mismatches) - 4} more)" if len(mismatches) > 4 else ""),
                details={"mismatches": mismatches},
                reproducer=(
                    f"from transformers import AutoTokenizer\n"
                    f"tok = AutoTokenizer.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"text = {repro_text!r}\n"
                    f"a = tok(text)['input_ids']\n"
                    f"b = tok(text, return_tensors={repro_backend!r})['input_ids'][0].tolist()\n"
                    f"assert a == b, (a, b)"
                ),
            )
        ]

    return [
        CheckFinding(
            check_id="tokenizer.return_tensors_consistency",
            suite=SUITE,
            status=Status.PASS,
            title="Tokenizer return_tensors consistency passed (EN & CJK)",
            message="List, PyTorch, NumPy, and encode() outputs match identically on English and CJK inputs.",
        )
    ]


def _check_batched_padding(tok: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    original_pad_token = tok.pad_token
    temp_pad_set = False
    if tok.pad_token is None and tok.pad_token_id is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
            temp_pad_set = True
        else:
            return [
                CheckFinding(
                    check_id="tokenizer.batched_padding",
                    suite=SUITE,
                    status=Status.SKIP,
                    title="Tokenizer has no pad_token or eos_token",
                    message="Skipped batched padding check because neither pad_token nor eos_token is defined.",
                )
            ]

    issues: list[str] = []
    batch = ["Hello", "Hello world this is a noticeably longer sentence for padding verification."]
    cjk_batch = ["你好", "你好世界这是一个明显更长的中文测试句子用于验证填充。"]

    try:
        for label, texts in (("EN", batch), ("CJK", cjk_batch)):
            try:
                out = tok(texts, padding=True)
                ids = out["input_ids"]
                if not isinstance(ids, list) or len(ids) != 2:
                    issues.append(f"{label} batched padding did not return 2 sequences")
                    continue
                if len(ids[0]) != len(ids[1]):
                    issues.append(f"{label} padded lengths unequal ({len(ids[0])} vs {len(ids[1])})")
                    continue
                mask = out.get("attention_mask")
                if mask is not None:
                    if len(mask) != 2 or len(mask[0]) != len(ids[0]) or len(mask[1]) != len(ids[1]):
                        issues.append(f"{label} attention_mask shape does not match input_ids")
                    else:
                        bad_vals = {v for row in mask for v in row if v not in (0, 1)}
                        if bad_vals:
                            issues.append(f"{label} attention_mask contains non-binary values {bad_vals}")
                        len0 = len(tok(texts[0])["input_ids"])
                        len1 = len(tok(texts[1])["input_ids"])
                        if len0 < len1 and 0 not in mask[0]:
                            issues.append(
                                f"{label} attention_mask has no 0s for padded shorter sequence "
                                f"(unpadded {len0} vs {len1}, padded {len(ids[0])})"
                            )
            except Exception as exc:
                issues.append(f"{label} batched padding=True crashed: {type(exc).__name__}: {exc}")

            try:
                import torch  # noqa: F401
                out_pt = tok(texts, padding=True, return_tensors="pt")
                if out_pt["input_ids"].ndim != 2 or out_pt["input_ids"].shape[0] != 2:
                    issues.append(f"{label} padding=True, return_tensors='pt' returned shape {tuple(out_pt['input_ids'].shape)}")
            except ImportError:
                pass
            except Exception as exc:
                issues.append(f"{label} padding=True, return_tensors='pt' crashed: {type(exc).__name__}: {exc}")
    finally:
        if temp_pad_set:
            tok.pad_token = original_pad_token

    if issues:
        return [
            CheckFinding(
                check_id="tokenizer.batched_padding",
                suite=SUITE,
                status=Status.FAIL,
                title="Batched padding=True failed or corrupted attention_mask",
                message="; ".join(issues[:4]),
                details={"issues": issues},
                reproducer=(
                    f"from transformers import AutoTokenizer\n"
                    f"tok = AutoTokenizer.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"if tok.pad_token is None: tok.pad_token = tok.eos_token\n"
                    f"out = tok({batch!r}, padding=True)\n"
                    f"print(out['input_ids'], out.get('attention_mask'))"
                ),
            )
        ]

    return [
        CheckFinding(
            check_id="tokenizer.batched_padding",
            suite=SUITE,
            status=Status.PASS,
            title="Batched padding=True passed",
            message="Equal padded sequence lengths and valid binary attention_mask verified on EN & CJK batches.",
        )
    ]


def _check_truncation(tok: Any, target: str, trust_remote_code: bool) -> list[CheckFinding]:
    issues: list[str] = []
    max_len = 5
    samples = (
        ("EN", "one two three four five six seven eight nine ten eleven twelve"),
        ("CJK", "一二三四五六七八九十十一十二十三十四十五"),
    )

    for label, text in samples:
        try:
            out = tok(text, truncation=True, max_length=max_len)
            ids, err = _extract_1d_ids(out["input_ids"])
            if err or ids is None:
                issues.append(f"{label} truncation=True: {err}")
            elif len(ids) > max_len:
                issues.append(f"{label} truncation=True, max_length={max_len} returned {len(ids)} tokens")
        except Exception as exc:
            issues.append(f"{label} truncation=True crashed: {type(exc).__name__}: {exc}")

    if issues:
        return [
            CheckFinding(
                check_id="tokenizer.truncation",
                suite=SUITE,
                status=Status.FAIL,
                title="Tokenizer truncation=True did not respect max_length",
                message="; ".join(issues[:4]),
                details={"issues": issues},
                reproducer=(
                    f"from transformers import AutoTokenizer\n"
                    f"tok = AutoTokenizer.from_pretrained({target!r}, trust_remote_code={trust_remote_code})\n"
                    f"out = tok('one two three four five six seven eight nine ten', truncation=True, max_length=5)\n"
                    f"assert len(out['input_ids']) <= 5, len(out['input_ids'])"
                ),
            )
        ]

    return [
        CheckFinding(
            check_id="tokenizer.truncation",
            suite=SUITE,
            status=Status.PASS,
            title="Tokenizer truncation=True passed",
            message=f"Verified output length <= {max_len} on EN & CJK inputs.",
        )
    ]


def run(ctx: CheckContext) -> list[CheckFinding]:
    if not _has_tokenizer_files(ctx):
        return [
            CheckFinding(
                check_id="tokenizer.load",
                suite=SUITE,
                status=Status.SKIP,
                title="No tokenizer files found",
                message="Skipped tokenizer checks because no tokenizer config/vocab files were found.",
            )
        ]

    if _has_custom_tokenizer(ctx) and not ctx.trust_remote_code:
        return [
            CheckFinding(
                check_id="tokenizer.load",
                suite=SUITE,
                status=Status.SKIP,
                title="Custom AutoTokenizer requires --trust-remote-code",
                message="tokenizer_config.json declares custom auto_map; re-run with --trust-remote-code.",
                file="tokenizer_config.json",
            )
        ]

    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(str(ctx.repo_dir), trust_remote_code=ctx.trust_remote_code)
    except Exception as exc:
        return [
            CheckFinding(
                check_id="tokenizer.load",
                suite=SUITE,
                status=Status.FAIL,
                title="AutoTokenizer.from_pretrained() failed",
                message=f"{type(exc).__name__}: {exc}",
                file="tokenizer_config.json",
                reproducer=(
                    f"from transformers import AutoTokenizer\n"
                    f"AutoTokenizer.from_pretrained({ctx.target!r}, trust_remote_code={ctx.trust_remote_code})"
                ),
            )
        ]

    findings: list[CheckFinding] = []
    findings.extend(_check_return_tensors_consistency(tok, ctx.target, ctx.trust_remote_code))
    findings.extend(_check_batched_padding(tok, ctx.target, ctx.trust_remote_code))
    findings.extend(_check_truncation(tok, ctx.target, ctx.trust_remote_code))
    return findings
