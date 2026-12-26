# hf-model-doctor

Pre-release linter and compatibility checker for Hugging Face model repositories.

Catches silent regressions before users hit them — `transformers` v5 `trust_remote_code` breaks, `save_pretrained()` config downgrades, tokenizer `return_tensors` / padding / truncation inconsistencies, processor single-vs-batch & video/audio crashes, and chat-template tool-calling failures — **without downloading gigabytes of model weights**.

---

## Quickstart

```bash
pip install hf-model-doctor
# Optional: include CPU torch, numpy, and pillow for tensor, meta-device, and multimodal checks
pip install "hf-model-doctor[full]"

# Check a local model directory or a Hugging Face repo ID
hf-model-doctor check Qwen/Qwen2.5-0.5B-Instruct
hf-model-doctor check openbmb/VoxCPM2 --trust-remote-code
hf-model-doctor check ./my-local-checkpoint --format markdown
```

When given a Hugging Face repo ID, `hf-model-doctor` downloads **only small metadata, tokenizer, template, and Python files** (`*.json`, `*.py`, `*.jinja`, `*.txt`, `*.model`, `README.md`) into a temporary directory and ignores all weight shards (`*.safetensors`, `*.bin`, `*.gguf`, etc.). Model instantiation checks run on PyTorch's `meta` device (0 bytes of weight memory).

---

## Check Suites

Run all suites by default, or select a subset with `--checks hygiene,chat_template`.

| Suite | What it catches | Real-world examples caught |
| :--- | :--- | :--- |
| `hygiene` | Invalid root JSON, Python AST syntax errors, missing `auto_map` modules/symbols, broken tokenizer file refs, invalid `README.md` YAML frontmatter | Missing local files or malformed configs before upload |
| `config_roundtrip` | Silent field drift or model downgrades on `save_pretrained() -> from_pretrained()` and `from_dict(to_dict())` | [google/tipsv2-l14-dpt PR #2](https://huggingface.co/google/tipsv2-l14-dpt/discussions/2) (`embed_dim: 1024 -> 768` silent downgrade on save/reload) |
| `transformers_compat` | Broken `auto_map` imports on the installed `transformers` version, custom `tie_weights(self)` overrides rejecting v5 kwargs, and `meta`-device init crashes | [moonshotai/Kimi-K2.5 PR #135](https://huggingface.co/moonshotai/Kimi-K2.5/discussions/135) (removed `is_torch_fx_available` import & `tie_weights` signature) |
| `tokenizer` | Mismatched token IDs across `return_tensors=None/"pt"/"np"` (English & CJK), `encode(return_tensors="pt")` parity, broken batched `padding=True` / `attention_mask`, and ignored `truncation=True, max_length=N` | [openbmb/VoxCPM2 PR #21](https://huggingface.co/openbmb/VoxCPM2/discussions/21) (CJK splitting bypassed on `return_tensors="pt"/"np"`, broken padding & truncation) |
| `processor` | Single `str` character-splitting vs `list[str]`, dropped top-level `**kwargs` (`max_length`, `return_tensors`), single `PIL.Image` vs batch crashes, synthetic 4-frame video preprocessing crashes, and HF audio dict/tuple format rejections | [MiniMaxAI/MiniMax-M3.1-Flash PR #30](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/discussions/30) (`_preprocess()` missing `do_convert_rgb`), [nvidia/llama-nemotron-rerank-vl-1b-v2 PR #19](https://huggingface.co/nvidia/llama-nemotron-rerank-vl-1b-v2/discussions/19), [Edge0/Audio8-TTS-Realistic-Air PR #5](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air/discussions/5) |
| `chat_template` | Jinja2 syntax errors, dropped tool definitions, assistant `tool_calls` with dict **and** OpenAI-style stringified JSON arguments, multi-turn `role="tool"` results, parallel tool calls, and `reasoning_content` / `thinking` branches | Catches `UndefinedError: 'str object' has no attribute 'items'` on stringified tool arguments across frontier templates |

---

## CLI Reference

```text
hf-model-doctor check <target> [options]

Options:
  --checks SUITES         Comma-separated suite names or 'all' (default: all)
  --format FMT            text | json | markdown | sarif (default: text)
  -o, --output PATH       Write formatted report to a file instead of stdout
  --fail-on LEVEL         error | warning | none (default: error)
  --trust-remote-code     Allow executing custom Python modules declared in auto_map
  --no-trust-remote-code  Disable executing custom Python modules (default)
  --revision REV          Hugging Face branch, tag, or commit SHA
  --token TOKEN           Hugging Face token (defaults to HF_TOKEN env var)

hf-model-doctor list-checks
```

Exit codes:
- `0`: Passed under `--fail-on` policy.
- `1`: One or more `FAIL` findings (or `WARN` when `--fail-on warning`).
- `2`: Usage or target resolution error.

---

## GitHub Action

Run `hf-model-doctor` on every PR or release tag in CI and automatically publish a Markdown summary to `GITHUB_STEP_SUMMARY` (plus optional SARIF upload for GitHub Code Scanning):

```yaml
name: Model Repo Checks

on: [push, pull_request]

jobs:
  doctor:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Run hf-model-doctor
        uses: Sam-Joshua-S/hf-model-doctor@v0.1.0
        with:
          target: "."
          trust-remote-code: "true"
          install-torch: "true"
          fail-on: "error"
          sarif-file: "hf-model-doctor.sarif"

      - name: Upload SARIF
        if: always()
        uses: github/codeql-action/upload-sarif@v3
        with:
          sarif_file: hf-model-doctor.sarif
```

---

## Security Note

`--trust-remote-code` is **off by default**. When a repository declares custom Python modules in `auto_map`, `hf-model-doctor` runs static AST hygiene checks safely and skips dynamic execution until you explicitly pass `--trust-remote-code`.

---

## Development

```bash
git clone https://github.com/Sam-Joshua-S/hf-model-doctor.git
cd hf-model-doctor
pip install -e ".[full,dev]"
pytest
```

## License

MIT
