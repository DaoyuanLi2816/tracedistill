<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/tracedistill/main/docs/banner.svg" alt="tracedistill — distill reasoning traces into a LoRA adapter (NVIDIA Nemotron silver medal)" width="100%">
</p>

<p align="center">
  <a href="https://github.com/DaoyuanLi2816/tracedistill/actions/workflows/ci.yml"><img src="https://github.com/DaoyuanLi2816/tracedistill/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/tracedistill/"><img src="https://img.shields.io/pypi/v/tracedistill" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.10--3.14-blue" alt="Python 3.10 through 3.14">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License: MIT">
  <a href="https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge"><img src="https://img.shields.io/badge/Kaggle-Silver%20·%2065%2F4182%20(Top%201.6%25)-C0C0C0" alt="Kaggle Silver"></a>
</p>

<h1 align="center">tracedistill</h1>

<p align="center"><b>Distill teacher chains-of-thought into a LoRA adapter — so a model re-derives every answer itself, where no code may run.</b></p>

`tracedistill` is the generalized core of team **VCDAD**'s **silver-medal** solution to the
[NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)
(**65 / 4182, Top 1.6%**), extracted into a small, tested library you can run on your own
data. The medal-winning code is preserved verbatim in [`competition/`](competition/) and
[pinned to this library byte-for-byte](tests/) by golden tests.

Give it `(problem, teacher chain-of-thought, answer)` triples and it trains a LoRA adapter
that **reasons step-by-step and then emits a parseable `\boxed{}`** — the recipe for tasks
where the grader can't run your code, so the solving procedure has to live inside the
model's own chain-of-thought.

---

## Why not just `SFTTrainer` on your traces?

Four design choices, each implemented as a library piece:

1. **A strict format contract** ([`formatting.py`](src/tracedistill/formatting.py)). The SFT
   target is built byte-for-byte identical to the eval protocol —
   `<think> … </think>\boxed{answer}` — and the reasoning (from the teacher trace) is
   **decoupled** from the final answer (rewritten with the *authoritative* label). Train
   input ≈ eval input, so the model reliably boxes a correct answer instead of trailing off.
2. **Two-phase `Train → Nudge`** ([`training.py`](src/tracedistill/training.py)). A hard,
   fast pass (high LR, clipping off) for broad coverage, then a tiny continuation (1/40 LR,
   cosine, clipping on) that squeezes the hard problem types while a balanced sprinkle of
   *fresh* easy data prevents catastrophic forgetting.
3. **Type-stratified batching** ([`sampling.py`](src/tracedistill/sampling.py)). With a tiny
   effective batch, a naive shuffle can make a whole batch one problem type and swing the
   gradient. A round-robin "deal the cards" order keeps every effective batch type-balanced.
4. **Architecture-aware LoRA** ([`lora.py`](src/tracedistill/lora.py)). The competition base
   is a hybrid **Mamba-2 + MoE** model, so targets cover the SSM `in_proj/out_proj` *and*
   attention (including Phi-3/4 `qkv_proj`) *and* MLP (including `gate_up_proj`), plus
   `detect_fused_moe_3d_params` detection for 3D fused MoE weights.

```mermaid
flowchart LR
  D["CoT dataset<br/>prompt · cot · answer · type"] --> F["format contract<br/>&lt;think&gt;…&lt;/think&gt;\boxed{}"]
  F --> S["two-phase split<br/>(hard in both)"]
  S --> P1["Phase 1 · Train<br/>lr 2e-4 · clip off"]
  P1 --> P2["Phase 2 · Nudge<br/>lr 5e-6 · cosine · clip on"]
  P2 --> A["LoRA adapter"]
```

## Install

```bash
pip install tracedistill            # light core: numpy / pandas / pyyaml
pip install "tracedistill[train]"   # + torch / transformers / trl / peft / datasets to train
```

The core (`build_records`, `extract_boxed`, `filter_traces`, `score_predictions`,
completion-only masking, stratified ordering, multi-format data loading, target selection,
and config validation) is **torch-free** — it imports and unit-tests without a GPU stack.

## 60 seconds

```python
import tracedistill as td

# 1. Load CSV / JSONL / JSON / Parquet traces and optionally drop inconsistent teacher traces.
df = td.load_cot_data("traces.jsonl")
clean_df, report = td.filter_traces(df, require_answer_consistency=True)

# 2. Build the <think>…</think>\boxed{} contract, stratified order, and LoRA targets.
records, types = td.build_records(clean_df)
order = td.build_stratified_index_order(types, batch_size=8, seed=42)
targets = td.target_modules_from_model(model)   # attention + Mamba SSM + Phi fused + MLP

# Hard rows intentionally appear in both phases; Phase 2's easy rows are a fresh reserve.
phase1_df, phase2_df = td.two_phase_split(clean_df, hard_types=["cryptarithm_deduce"], seed=42)
```

Full two-phase training and boxed evaluation on an already-LoRA'd model:

```python
from tracedistill import TwoPhaseConfig, PhaseConfig, train_two_phase, evaluate_model

cfg = TwoPhaseConfig(hard_types=["cryptarithm_deduce", "cryptarithm_guess"],
                     filter_inconsistent_traces=True,
                     phase1=PhaseConfig.train(), phase2=PhaseConfig.nudge())
train_two_phase(model, tokenizer, df, cfg)   # Phase 2 continues from Phase 1's weights

summary = evaluate_model(model, tokenizer, eval_prompts, eval_answers, max_new_tokens=512)
print(f"acc={summary.accuracy:.1%} (95% CI {summary.wilson_ci_95}) parse={summary.parse_rate:.1%}")
```

> **Practical note on base (non-instruct) models & chat templates:** `evaluate_model`
> automatically passes `use_cache=True` and includes chat-template stop tokens via
> `resolve_eos_token_ids` (such as `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`). If you
> LoRA-fine-tune a **non-instruct base model** with a frozen `lm_head` using a ChatML
> template, the base model's `<|im_end|>` embedding may never have been trained — prefer
> an Instruct backbone (or unfreeze `lm_head` / stop on the model's native EOS token).

## CLI

One YAML config drives an end-to-end run (load base model → architecture-aware LoRA →
`Train → Nudge` → save / package the adapter):

```bash
tracedistill --cfg examples/configs/quickstart.yaml             # small single-GPU
tracedistill --cfg examples/configs/reproduce_competition.yaml  # the medal setup (Kaggle)
tracedistill --cfg examples/configs/quickstart.yaml --dry-run   # validate data/split, no GPU
```

## Measured: does distilling the *trace* actually help? (GSM8K, one RTX 4080)

[`examples/gsm8k_trace_distillation.py`](examples/gsm8k_trace_distillation.py) runs four
arms on a **base (non-instruct) Qwen2.5-0.5B + LoRA** through the public API and scores
**boxed-answer accuracy** on held-out GSM8K (greedy, parse `\boxed{}` exactly like a
grader). Every trained arm uses completion-only labels: the prompt is excluded from the
loss at the token boundary. The answer-only and one-phase trace arms use the same
initialization and optimizer settings; the reasoning trace between the `<think>` tags is
their only training-target difference.

<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/tracedistill/main/docs/results.svg" alt="GSM8K results: trace distillation reaches 31.5% to 33.0% accuracy, versus 10.0% for answer-only SFT and 13.0% zero-shot" width="92%">
</p>

| arm | boxed accuracy | parse rate | hard-problem acc (≥5 steps) |
|---|--:|--:|--:|
| zero-shot (base, no training) | 13.0% | 33.0% | 6.1% |
| answer-only SFT | 10.0% | 100.0% | 3.0% |
| **trace-distill, 1 phase** | **31.5%** | 99.5% | 3.0% |
| **trace-distill, 2 phase (Train→Nudge)** | **33.0%** | 99.0% | **12.1%** |

**The trace is the signal.** With nearly identical parse rates, one-phase trace
distillation beats answer-only SFT by **21.5 percentage points** (31.5% vs 10.0%). The
two-phase recipe reaches **33.0%**, about **2.5×** the 13.0% zero-shot accuracy.

**Formatting and solving separate cleanly.** Answer-only SFT reaches a 100% parse rate but
only 10.0% accuracy: learning to emit `\boxed{}` is not enough. Both trace arms retain
~99% parse rates while tripling the answer-only accuracy.

**Nudge targets the tail.** The hard-focused second phase moves overall accuracy from
31.5% to 33.0%, while ≥5-step accuracy rises from 3.0% to 12.1%. Because the two-phase
arm also changes the data schedule, this is a recipe comparison rather than an isolated
causal estimate of the Nudge step.

The complete run uses one seed and 200 held-out examples on a 0.5B model. Exact package
versions, hardware, data fingerprints, commit, and per-bucket results are in the
[machine-readable result](results/gsm8k-qwen2.5-0.5b-v0.2.0.json) and
[reproducibility notes](docs/reproducibility.md).

```bash
pip install "tracedistill[train]" datasets
python examples/gsm8k_trace_distillation.py        # ~45 min on one RTX 4080 (16 GB)
```

## Measured: 3B symbolic Countdown study & honest scope (A100-80GB)

To test `tracedistill` at 3B scale **and** probe where verbose synthetic traces do *not* beat
direct supervision, [`examples/countdown_trace_distillation_3b.py`](examples/countdown_trace_distillation_3b.py)
evaluates `Qwen/Qwen2.5-3B-Instruct` + LoRA across **6 controlled arms** on a held-out
500-problem symbolic Countdown test set (300 3-number + 200 4-number targets, exact AST
grading, 2,000 training pairs, verbatim JSON in
[`results/countdown-qwen2.5-3b-v0.3.0.json`](results/countdown-qwen2.5-3b-v0.3.0.json)):

<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/tracedistill/main/docs/results-countdown-3b.svg" alt="tracedistill v0.3.0 3B Countdown 6-arm study: zero-shot 3.4%, answer-only SFT 35.4% in 18.9 tokens, 2-phase trace 30.4% with 99.6% parse rate, and filter_traces catches 600/600 noisy traces while cutting runtime 15.5%." width="92%">
</p>

| arm (`Qwen2.5-3B-Instruct`, `n=500`) | exact acc | 95% Wilson CI | parse rate | 3-num acc | 4-num acc | avg tokens | wall (s) |
|---|--:|--:|--:|--:|--:|--:|--:|
| zero-shot | 3.4% | [2.1%, 5.4%] | 35.0% | 5.7% | 0.0% | 242.2 | 125.0 |
| **answer-only SFT** | **35.4%** | [31.3%, 39.7%] | **100.0%** | **39.7%** | **29.0%** | **18.9** | 311.3 |
| trace-distill, 1 phase | 30.4% | [26.5%, 34.6%] | 96.4% | 39.7% | 16.5% | 154.8 | 497.1 |
| **trace-distill, 2 phase (Train→Nudge)** | **30.4%** | [26.5%, 34.6%] | **99.6%** | **39.7%** | 16.5% | 151.6 | 485.2 |
| 30% corrupted traces (unfiltered) | 27.6% | [23.9%, 31.7%] | 98.2% | 34.3% | 17.5% | 155.3 | 493.5 |
| 30% corrupted traces (`filter_traces`) | 27.0% | [23.3%, 31.1%] | 96.2% | 34.0% | 16.5% | 155.8 | **417.2** |

Three honest takeaways that pair directly with the GSM8K table above:

1. **Know when traces help vs when direct SFT wins.** On GSM8K (compressed scalar answers behind
   multi-step word arithmetic), trace distillation beats answer-only SFT by **+23.0 pp**
   (`33.0%` vs `10.0%`). On short symbolic Countdown, the target expression itself
   (`\boxed{(8 - 3) * (6 + 2)}`) *is* the full 19-token derivation, so answer-only SFT reaches
   `35.4%` (`29.0%` on 4-num) vs `30.4%` (`16.5%` on 4-num) for verbose 155-token search traces.
   Distill traces when the final answer hides latent reasoning steps — not when the answer
   already encodes the derivation.
2. **Two-phase `Train → Nudge` tightens format compliance on hard splits.** Compared to 1-phase
   trace distillation at equal `30.4%` accuracy, 2-phase lifts overall parse rate from `96.4%`
   to **`99.6%`** (`+3.2 pp`) and hard 4-number parse rate from `93.0%` to **`99.5%`**
   (`+6.5 pp`) with slightly shorter rollouts (`151.6` vs `154.8` tokens).
3. **`filter_traces` + decoupled answer re-boxing complement each other.** Under 30% corrupted
   traces (600/2,000 poisoned rows), `filter_traces(require_answer_consistency=True)` catches
   **600 / 600 bad traces (100% precision & recall)** and cuts wall-clock runtime by **15.5%**
   (`417.2s` vs `493.5s`). Meanwhile, because `build_records` always strips the teacher's boxed
   answer and re-boxes the authoritative label, even the unfiltered arm stays within 0.6 pp
   (`27.6%` vs `27.0%`, overlapping 95% CIs) at the cost of training on noisy intermediate
   reasoning. Use `filter_traces` when you have surplus teacher samples (rejection sampling) or
   want clean reasoning traces without wasting compute on corrupted generations.

## The competition result

On the hidden test set, the two-phase recipe on `Nemotron-3-Nano-30B-A3B` reached a
**silver medal (65 / 4182, Top 1.6%)**. ~84% of the benchmark is "free" points that almost
everyone clears (gravity, unit conversion, Roman numerals, ciphers); the ranking is decided
by two hard families — **cryptarithm** and **bit-manipulation** — which is exactly what the
two-phase `Nudge` and the hard/easy split target. See [`docs/solution.md`](docs/solution.md),
[`docs/dataset.md`](docs/dataset.md) and [`docs/model-card.md`](docs/model-card.md) for the
full methodology, and [`competition/`](competition/) for the verbatim solution.

## How it compares

| | naive `formatting_func` SFT | `tracedistill` |
|---|---|---|
| Loss target | full rendered conversation | assistant completion only |
| Target format | freeform text | strict `<think>…</think>\boxed{}` contract |
| Answer source | as written in the trace | decoupled — official label re-boxed |
| Schedule | single pass | two-phase `Train → Nudge` |
| Batching | shuffle | type-stratified round-robin |
| LoRA targets | attention (+ MLP) | + **Mamba-2 SSM** `in_proj/out_proj` |

## Provenance & validation

- [`competition/`](competition/) — the original silver-medal solution, **unmodified**.
- [`tests/`](tests/) — **golden tests**: `tests/reference_impl.py` holds verbatim copies of
  the competition's `build_records` / `build_stratified_index_order`, and the suite asserts
  `tracedistill` reproduces them **byte-for-byte** over hundreds of fuzzed cases. The 50+
  light-core tests run in well under a second; the optional training layer has a separate
  compatibility job.

The official Kaggle **Certificate of Achievement** — Silver Medalist, 65th of 4182 teams:

<p align="center">
  <a href="https://www.kaggle.com/certification/competitions/distiller/nvidia-nemotron-model-reasoning-challenge"><img src="https://raw.githubusercontent.com/DaoyuanLi2816/tracedistill/main/competition/certificate.png" alt="Kaggle Certificate of Achievement — Daoyuan Li, Silver Medalist, NVIDIA Nemotron Model Reasoning Challenge" width="72%"></a>
</p>

## Citation

```bibtex
@misc{li2026tracedistill,
  title  = {tracedistill: Two-Phase LoRA Trace-Distillation for Reasoning Models},
  author = {Li, Daoyuan},
  year   = {2026},
  note   = {Silver medal (65/4182), NVIDIA Nemotron Model Reasoning Challenge},
  url    = {https://github.com/DaoyuanLi2816/tracedistill}
}
```

## License

[MIT](LICENSE). The license covers the code and documentation in this repository; it does
**not** extend to the competition data or the base model, which remain under their
respective terms (see [`data/README.md`](data/README.md)).
