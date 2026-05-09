# Known caveats

A running list of caveats, gotchas, and footnotes the bench user should know.
Update this file when something new bites you.

## Cloud-reader bias in published numbers

Every "X% LongMemEval" headline you see in 2025-2026 used a cloud reader
(GPT-4o, Gemini, Claude). The systems that brand themselves "local-first" do
the same. This benchmark uses local readers exclusively, so absolute scores
will be lower than the published numbers — that does not mean the systems
are worse, it means the published numbers measured something different.

When comparing to published scores, anchor on:
- **GPT-4o full-context, no memory**: 63.8% (LongMemEval paper)
- **GPT-4o-mini full-context, no memory**: 55.4%
- **Oracle GPT-4o**: 82.4% (paper ceiling)

Anything below 50% with memory means the memory system is hurting accuracy.

## LongMemEval-S vs LongMemEval-S\*

Mem0 published 93.4% on a sub-variant called "LongMemEval-S\*" with no public
methodology. Several labs have failed to replicate. We use the standard
LongMemEval-Oracle and LongMemEval-S sets and refuse to mix the headline
numbers. Every result in this repo names the exact subset.

## Judge bias 3-5 pp

Cloud judges (Claude, GPT) prefer cloud-reader outputs. Quantified at 3-5
percentage points in arXiv:2310.17631. Our local-reader runs may therefore
under-state the true score by that margin. We cross-check with the local
Llama judge whenever divergence > 5pp.

## Qwen 3 thinking mode

Qwen 3 emits chain-of-thought reasoning before the answer when not gated.
We pass `think: false` to the chat API, but if you see empty hypotheses,
the model exhausted `num_predict` on hidden CoT. Workaround: increase
`num_predict` or switch reader to `llama3.1:8b`.

## Mem0 OSS vs Cloud parity

Mem0 explicitly states OSS gives "directionally similar but not identical"
numbers vs their managed cloud (which has proprietary token-efficient
optimizations). We benchmark OSS only. Their cloud number cannot be
reproduced without their managed platform.

## Per-question isolation matters

If you forget to call `adapter.reset()` before a question, memory from the
previous question leaks in and inflates the score. The harness handles this
in `run_one_question()` but **do not bypass it** if you write your own loop.

## Stratified-sample categories are tiny

In the 50-question subset, single-session-preference has only 3 questions.
A single failure shifts that category's score by 33pp. Treat per-category
numbers as indicative only; aggregate scores are the real signal.

## CPU vs GPU numerical drift

CPU inference defaults to FP32 / BF16; many GPU kernels use FP16. Numbers
across CPU and GPU may differ by 1-3pp on long-context questions. This bench
uses CPU exclusively. If you re-run on GPU, document the precision in your
report.

## Ollama tag drift

Ollama's model registry is not a stable spec — what's listed today may be
renamed tomorrow. Verify model availability with
`curl https://ollama.com/library/<modelname>` before opening an issue. As of
May 2026: `qwen3:8b`, `qwen3:14b`, `llama3.1:8b`, `nomic-embed-text` exist;
`qwen3:7b`, `llama3.3:8b` do not.

## ANTHROPIC_API_KEY trap

The Claude judge spawns the Claude Code CLI via subprocess. If
`ANTHROPIC_API_KEY` is set in your environment, the CLI will use the API
(real money) instead of your subscription (flat-rate). The harness explicitly
strips the variable, but if you build your own judge wrapper, do the same.

## Sample-noise estimate

50 questions with a 70% true score has a ~95% CI of roughly ±13pp. Anything
inside that band is noise. Move to the full 500-question LongMemEval-S for
1pp-grain comparisons.
