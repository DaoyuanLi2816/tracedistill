# Changelog

All notable changes are documented here. Releases follow semantic versioning.

## [0.3.0] - 2026-12-27

### Added

- **Boxed-answer parsing & torch-free evaluation API (`formatting.py`, `eval.py`)**:
  - Added `extract_all_boxed`, `extract_boxed` (balanced brace depth), `normalize_answer`, and `answers_match` in `formatting.py` (while keeping `strip_boxed` / `build_record` / `build_records` byte-for-byte identical to the golden reference).
  - Added torch-free `EvalSummary`, `wilson_interval`, `resolve_eos_token_ids`, `score_predictions`, and lazy-torch `evaluate_model` (with KV cache enabled via `use_cache=True` and chat-template stop tokens such as `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>` included automatically).
- **Teacher trace consistency filtering & multi-format loading (`data.py`)**:
  - Added `load_cot_data` supporting `.csv`, `.jsonl`, `.json`, and `.parquet` datasets.
  - Added `FilterReport` and `filter_traces` for consistency rejection sampling against authoritative answers, length bounds (`min_cot_len`, `max_cot_len`), and prompt deduplication.
  - Added `filter_inconsistent_traces`, `max_cot_len`, and `fp16` on `TwoPhaseConfig` and `RunConfig`, plus `return_history=False` on `train_two_phase` and filter diagnostics in `--dry-run` / `summarize_data`.
- **Expanded architecture-aware LoRA support (`lora.py`)**:
  - Added Phi-3 / Phi-4 fused projection targets (`FUSED_ATTENTION_TARGETS = ("qkv_proj",)` and `FUSED_MLP_TARGETS = ("gate_up_proj",)`) and `detect_fused_moe_3d_params(model)` warning helper for 3D fused MoE weights.
- **3B A100-80GB 6-arm Countdown study (`examples/countdown_trace_distillation_3b.py`, `results/countdown-qwen2.5-3b-v0.3.0.json`, `docs/results-countdown-3b.svg`)**:
  - Evaluated `Qwen/Qwen2.5-3B-Instruct` across 6 arms (`zero_shot`, `answer_only_sft`, `trace_distill_1phase`, `trace_distill_2phase`, `noisy_30pct_unfiltered`, `noisy_30pct_consistency_filtered`) with exact AST grading on 500 unseen problems.

### Fixed

- Fixed `load_in_4bit=True` being silently ignored when the CLI (`tracedistill.run`) falls back to `transformers + peft` without Unsloth: now configures `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, ...)` and calls `prepare_model_for_kbit_training`.
- Updated Python classifier range to `3.10–3.14` and CI/release workflows (`checkout@v7`, `setup-python@v7`, `attest-build-provenance@v4`, automatic GitHub Release wheel/sdist upload).

## [0.2.0] - 2026-07-26

### Added

- Token-boundary-safe completion-only masking with dependency-light tests.
- GPU-free `--dry-run` validation for configs, datasets, and phase splits.
- Reproducible GSM8K result records with seeds, data fingerprints, environment
  versions, hardware, and commit provenance.
- Python 3.10–3.13 CI, linting, package checks, release attestations, and signed
  distribution-channel provenance.
- Contribution, security, citation, and structured issue-reporting guidance.

### Changed

- The public GSM8K comparison was rerun under the completion-only objective.
- Custom stratified DataLoaders are now prepared by Accelerate and account for
  distributed world size when constructing effective batches.
- Configuration validation now rejects misspelled phase options before model loading.
- The package metadata uses the SPDX `MIT` expression and bounded ML-stack compatibility
  ranges.

## [0.1.1] - 2026-07-11

- Added assistant-completion-only training labels.
- Fixed nested-brace handling in boxed answers.
- Improved compatibility across Transformers and TRL versions.

## [0.1.0] - 2026-06-23

- Initial library release extracted from the silver-medal competition solution.

[0.3.0]: https://github.com/DaoyuanLi2816/tracedistill/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/DaoyuanLi2816/tracedistill/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/DaoyuanLi2816/tracedistill/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/DaoyuanLi2816/tracedistill/releases/tag/v0.1.0
