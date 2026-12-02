# mobile-llm-bench

Benchmarks language models intended for mobile devices; measurements are taken on a separate
machine at reduced precision.

## Language

**Host device**:
The CUDA machine that executes a **benchmark run**. Never the mobile hardware a **target model**
is aimed at.
_Avoid_: server, backend, machine

**Target model**:
A language model whose size or precision suits mobile inference, and which is the subject of a
**benchmark run**.
_Avoid_: mobile model, edge model

**Benchmark run**:
One evaluation of a **target model** at an explicitly chosen precision.
_Avoid_: experiment, job, test

**Runner**:
The named implementation that performs inference during a **benchmark run**. A run's arithmetic
comes from its **runner**, not from the evaluation harness.
_Avoid_: backend, adapter, model type

**Plugin**:
A separately installed package that adds a **runner** to the evaluation harness without modifying
it.
_Avoid_: extension, addon, integration

**Quantization configuration**:
The complete description of how a model's weights are reduced in precision. It belongs to a
**benchmark run**, not to the **target model**.
_Avoid_: quant config, bnb config, quant args

**Legacy quantization flags**:
The bare boolean arguments that used to request reduced precision. They are accepted at a
**runner**'s boundary and translated into a **quantization configuration**.
_Avoid_: old flags, deprecated args, load flags
