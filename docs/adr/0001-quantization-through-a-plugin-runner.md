# Quantization is a runner feature, not a checkpoint property

A **benchmark run** exists to compare a **target model** at several precisions, so the
**quantization configuration** must be selectable per run from the command line. We therefore add
an lm-eval model **plugin** (`--model hf-bnb`) that subclasses the harness's HuggingFace runner and
converts the **legacy quantization flags** into a transformers `BitsAndBytesConfig` before the model
is created.

## Considered Options

**Put `quantization_config` in the checkpoint's `config.json`.** This needs no code and does work
under transformers 5, because the harness reads `config.quantization_config`, converts it with
`AutoQuantizationConfig.from_dict`, and forwards it. Rejected because the checkpoint then becomes
permanently quantized: comparing fp16 against 4-bit and 8-bit needs one copy of the model per
variant, the precision no longer appears in the command that produced a score, and a run that
should have been full precision silently is not. Quantization would be opt-out instead of opt-in.

**Pass `quantization_config` through `--model_args`.** Not possible with any harness version we
target: `HFLM.__init__` always passes its own `quantization_config=` keyword into `_create_model`,
so a user-supplied one arrives as `**kwargs` and Python raises `TypeError: got multiple values for
keyword argument 'quantization_config'`. The classic `--model_args` parser additionally splits on
commas, so a nested object cannot be expressed at all.
