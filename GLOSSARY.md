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
One evaluation of a **target model** at one **precision label**, executed as a sequence of
**evaluation units** followed by an **aggregate step**.
_Avoid_: experiment, job, test

**Evaluation unit**:
One member of a **benchmark run**'s **taskgroup**, evaluated by a process of its own so that a long
run can resume and survive a crash. A unit whose process dies is retried as the smaller
**evaluation units** it is made of — its children, named by the harness's own group members — down
to the individual tasks.
_Avoid_: shard, chunk, sub-run, subtask

**Taskgroup**:
The named group of **evaluation units** a **benchmark run** covers, taken from the evaluation
harness's own group configuration rather than written out by this project, and scored whole by the
**aggregate step**.
_Avoid_: task suite, benchmark suite, unit list

**Aggregate step**:
The closing phase of a **benchmark run**, in which the whole taskgroup is scored again with every
response served from the **response cache**, producing the numbers that are reported.
_Avoid_: final pass, rollup, merge

**Response cache**:
A store of model responses keyed by the request that produced them and by nothing else, so it
carries no identity of the **target model** or precision that filled it.
_Avoid_: results cache, sample store

**Child log**:
The file a **benchmark run** keeps of what one child process said, whether that process was spawned
for an **evaluation unit** or for the **aggregate step**: the lines it wrote, with a progress bar's
redraws collapsed into the single line that bar occupies, so the log reads as lines rather than as
one line rewritten thousands of times.
_Avoid_: unit log, task log, harness log

**Fingerprint**:
The record a results directory keeps of the **target model**, its revision, the **precision label**,
the resolved model arguments and the **evaluation units** its numbers cover, since the **response
cache** carries no identity of its own. A **fingerprint** that differs from the current invocation
in the model, its revision, the precision label or the arguments is refused before any inference,
unless the user forces it. The units are recorded rather than gated: a run may widen a directory
that covered part of a taskgroup, and the **aggregate step** is what refuses to score a taskgroup a
directory holds only part of.
_Avoid_: metadata, manifest, config, run info

**Precision label**:
The `4bit` or `8bit` name a **benchmark run** is filed under, which records its precision without
describing its **quantization configuration**.
_Avoid_: precision, quant level, mode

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
