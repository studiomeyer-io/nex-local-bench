# Methodology

## What this benchmark measures

`nex-local-bench` measures the **end-to-end question-answering accuracy** of
four memory systems when paired with **local LLM readers** on the
LongMemEval-Oracle question set.

End-to-end means: ingest a multi-session chat history, ask a question,
retrieve relevant memory, generate an answer, judge correctness.

We do **not** measure:
- Pure retrieval recall (top-K accuracy on gold-standard memories)
- Storage size or write throughput
- Multi-tenant isolation guarantees
- Privacy / locality of the memory system itself

## Why local readers

Every published score for memory-backed LLM systems uses a cloud reader
(GPT-4o, Gemini, Claude). The systems that brand themselves "local-first"
(MemPalace, OMEGA, Owletto) still report numbers using cloud readers. This
benchmark fills that gap: same question set, same memory systems, but a
local reader running on consumer-grade CPU.

The local reader is not the strongest model available — it's a representative
of what someone actually deploying a memory-backed assistant on their own
hardware would have access to. We use:
- **Qwen 3 8B** — fast, recent, multilingual
- **Qwen 3 14B** — sweet spot for quality on consumer CPU
- **Llama 3.1 8B** — Meta's reference model, used by the LongMemEval paper

All Q4_K_M quantization, ~5-9 GB on disk.

## Question set

We use **LongMemEval-Oracle** (500 questions) and sample a **stratified
50-question subset** for the pre-flight. Stratification is proportional to
each category's share of the full set:

| Category | Full set | Subset |
|---|---|---|
| knowledge-update | 78 | 8 |
| multi-session | 133 | 13 |
| single-session-assistant | 56 | 6 |
| single-session-preference | 30 | 3 |
| single-session-user | 70 | 7 |
| temporal-reasoning | 133 | 13 |
| **Total** | **500** | **50** |

Sampling uses a fixed seed (`20260509`) for full reproducibility. Each
selected question_id is committed to `data/oracle_50q_stratified.json`.

## Eval pipeline

For each question:

1. `adapter.reset()` — allocate fresh per-question scope (tenant_id, user_id, agent_id, group_id)
2. `adapter.add_conversation(haystack_sessions, haystack_dates)` — ingest history
3. `context = adapter.query(question)` — retrieve relevant snippets
4. `hypothesis = reader.generate(prompt(context, question))` — local LLM generates answer
5. `verdict = judge.judge(question, expected, hypothesis)` — Claude or Llama judges

### Reader prompt

```
System: You are a helpful assistant answering questions about a user's past
conversations.

Memory:
{context}

---
Today is {question_date}.
Question: {question}
Answer:
```

The reader is told to use only memory, abstain when memory does not contain
the answer, and be concise. We pass `think: false` to suppress Qwen 3's
chain-of-thought.

### Judge prompt

The judge sees `(question, expected, hypothesis)` and returns a single-line
JSON: `{"verdict": "correct|partial|wrong", "reason": "..."}`.

Judging rules:
- **correct** if the hypothesis contains the key info from expected (paraphrasing OK)
- **partial** if some but not all
- **wrong** if incorrect or fails to address the question
- For abstention questions (expected is "I don't know" / refusal): correct if
  hypothesis admits not knowing

### Score

We report two numbers per (system × reader) cell:
- **score%** = correct / total × 100
- **score_with_partial%** = (correct + 0.5 × partial) / total × 100

Per-category breakdown is also written.

## Reproducibility

- Stratified sample uses a fixed seed
- `temperature=0.0` on every reader and judge call
- All prompts and SQL are committed in this repo
- `requirements.txt` pins major dependencies
- Each run writes `run_meta.json` with full configuration

## Judge bias

LLM-as-judge has known biases. We mitigate by:

1. **Cross-validation with two judges**. Primary: Claude Haiku 4.5 via
   subscription. Cross-check: Llama 3.1 8B locally. If they disagree on more
   than 5pp of questions, the run is flagged "judge-bias-suspected".

2. **Identical prompts**. Both judges see exactly the same prompt to make the
   disagreement signal interpretable.

3. **Vendor-of-judge disclosure**. Every result includes the judge's name +
   model in the JSONL.

We do not use judge-ensembling (taking majority vote of N judges) because
it would mask the bias rather than measure it.

## Per-question isolation

A core principle: **memory between questions must not bleed**. Each question
gets a fresh scope:

| System | Isolation mechanism |
|---|---|
| Nex | unique `tenant_id` per question; data deleted in `close()` |
| Mem0 | unique `user_id` + per-question Chroma collection |
| Graphiti | unique `group_id` |
| Letta | new agent per question, deleted in `close()` |

This guarantees that a high score on Q42 cannot be a side-effect of having
ingested Q41's history.

## What we deliberately do not optimize

- Hyperparameter sweeps. We use the OOTB defaults of each system because the
  point is to measure what users actually get.
- Prompt engineering for the reader. The prompt is fixed and minimal.
- Memory system fine-tuning. No re-ranker tweaks, no embedding-model swaps.
  Out-of-the-box only.

When a system clearly exposes a config knob that is part of its standard
operating mode (e.g. Mem0's vector backend choice, Letta's archival memory
size), we use the documented default.

## Limitations

- **CPU-only inference** is slow. Numbers may differ on GPU due to different
  numerical precision (CPU defaults to BF16/FP32, GPU often FP16). We
  document the exact configs.
- **Pre-flight is 50 questions**. Not statistically robust per-category.
  Proportions are 3-13 per category. Treat per-category numbers as
  indicative; only the aggregate is meaningful.
- **English only**. LongMemEval is English; non-English performance is
  out-of-scope.
- **Single-pass eval**. Each question is run once. Variance from sampling
  noise is not yet quantified.
