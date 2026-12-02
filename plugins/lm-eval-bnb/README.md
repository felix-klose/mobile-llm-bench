# lm-eval-bnb

An [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) model plugin that keeps the old
`load_in_4bit` / `load_in_8bit` command line working on transformers 5.

transformers 4.x accepted those booleans directly as `from_pretrained` arguments and deprecated them;
5.x removed them, so the keys reach the model constructor and raise
`TypeError: __init__() got an unexpected keyword argument 'load_in_8bit'`. The harness forwards
unrecognised `--model_args` verbatim, which is why plain `--model hf` breaks. This plugin intercepts
them, builds a `BitsAndBytesConfig`, and forwards everything else untouched.

## Install

Plugin entry points exist in lm-eval 0.4.14 and later; 0.4.13 is the last release without them, so
install the harness from source for now:

```bash
pip install "lm-eval[hf] @ git+https://github.com/EleutherAI/lm-evaluation-harness"
pip install -e path/to/plugins/lm-eval-bnb
```

The `[hf]` extra matters: the harness keeps `transformers` and `accelerate` there, but imports
`accelerate` at the top of its HuggingFace model module, so a bare git install cannot load this
plugin. The plugin declares those dependencies too, so installing it afterwards also repairs the gap.

Requires a CUDA host, `transformers>=4.45` and `bitsandbytes>=0.46.1` (the floor transformers 5
itself enforces). The harness is deliberately **not** a declared dependency — the version this
plugin needs is not on PyPI; see Troubleshooting.

## Use

Quantization is opt-in per run; without the flags the runner forwards to plain HFLM.

```bash
# 4-bit, opinionated defaults: nf4 weights, double quantization, float16 compute
lm-eval run --model hf-bnb \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,load_in_4bit=true \
  --tasks hellaswag

# 8-bit
lm-eval run --model hf-bnb \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,load_in_8bit=true \
  --tasks hellaswag

# 4-bit with the knobs spelled out
lm-eval run --model hf-bnb \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,load_in_4bit=true,bnb_4bit_quant_type=nf4,bnb_4bit_use_double_quant=true,bnb_4bit_compute_dtype=bfloat16 \
  --tasks hellaswag
```

Without the plugin installed, `--plugins lm_eval_bnb` imports the module directly on a git checkout
of the harness and registers the same runner.

## Troubleshooting

### `ValueError: Attempted to load model 'hf-bnb', but no model for this name found!`

The installed harness predates plugin entry points, so it never looks at the plugin even though the
plugin installed fine. `lm-eval` 0.5.0.dev1 is the only version on PyPI that satisfies
`>=0.4.14` — and it is *older* than the git-only 0.4.14.dev0 that introduced plugin discovery, so
installing the plugin with `lm-eval` from PyPI resolves to a version that cannot see it. That is
also why `lm-eval` is not declared as a dependency here.

Ask the plugin what it thinks of the installed harness:

```bash
python -m lm_eval_bnb
# ok: lm_eval 0.4.14.dev0 resolves --model hf-bnb
```

If it disagrees, reinstall the harness from source, then the plugin:

```bash
pip install --force-reinstall "lm-eval[hf] @ git+https://github.com/EleutherAI/lm-evaluation-harness"
pip install -e path/to/plugins/lm-eval-bnb
```

### `ERROR ... Failed to load plugin 'hf-bnb' ...: No module named 'accelerate'`

The harness is installed without its `hf` extra, which is where it keeps `accelerate` and
`transformers` — yet its HuggingFace model module imports `accelerate` immediately, so the entry
point cannot be loaded. The harness only logs this and carries on, which then surfaces as "no model
for this name found". Install the missing dependencies:

```bash
pip install "lm-eval[hf] @ git+https://github.com/EleutherAI/lm-evaluation-harness"
pip install -e path/to/plugins/lm-eval-bnb
```

## Defaults and rules

| Argument | Default |
| --- | --- |
| `bnb_4bit_quant_type` | `nf4` |
| `bnb_4bit_use_double_quant` | `true` |
| `bnb_4bit_compute_dtype` | the `dtype` you passed, else `float16` |
| `bnb_4bit_quant_storage` | transformers' default |

- Accepted arguments: `load_in_4bit`, `load_in_8bit`, `bnb_4bit_quant_type`,
  `bnb_4bit_compute_dtype`, `bnb_4bit_use_double_quant`, `bnb_4bit_quant_storage`. All are removed
  from what reaches `from_pretrained`.
- Anything else starting with `bnb_` or `load_in_` is a `TypeError`: a misspelled knob would
  otherwise be forwarded to transformers and ignored.
- Flags accept `true`/`false` and `1`/`0` (any case). `yes`/`on` are rejected rather than guessed at.
- `load_in_4bit` and `load_in_8bit` together is a `ValueError`; so are 4-bit knobs combined with
  8-bit or with no quantization at all.
- A checkpoint that already declares a quantization config cannot be re-quantized with these flags.
- The runner requires CUDA and fails before loading anything on any other device; use `--model hf`
  for an unquantized run elsewhere.

## Development

```bash
uv venv .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python "git+https://github.com/EleutherAI/lm-evaluation-harness" pytest ruff
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m pytest
```
