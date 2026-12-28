"""Evaluation helpers for boxed-answer reasoning models.

``score_predictions`` and ``wilson_interval`` are pure standard-library (torch-free)
and use the same brace-balanced :func:`~tracedistill.formatting.extract_boxed` parser as
the training format contract. :func:`evaluate_model` lazily imports torch for batched
greedy evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .formatting import DEFAULT_PROMPT_SUFFIX, answers_match, extract_boxed

__all__ = [
    "EvalSummary",
    "wilson_interval",
    "resolve_eos_token_ids",
    "score_predictions",
    "evaluate_model",
]

_CHAT_STOP_TOKENS = (
    "<|im_end|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "<|end|>",
    "<|endoftext|>",
)


def resolve_eos_token_ids(tokenizer) -> list[int]:
    """Collect the tokenizer's EOS id(s) plus any chat-template turn-end stop tokens.

    Base (non-instruct) models such as ``Qwen/Qwen2.5-3B`` often ship a ChatML
    ``chat_template`` ending in ``<|im_end|>`` while ``generation_config.eos_token_id``
    only lists ``<|endoftext|>``. Passing only the base EOS lets fine-tuned models run
    past ``<|im_end|>`` into hallucinated follow-up turns, corrupting ``extract_boxed``
    and wasting generation tokens.
    """
    ids: list[int] = []
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        ids.extend(int(x) for x in raw_eos if isinstance(x, int))

    template = getattr(tokenizer, "chat_template", None) or ""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if callable(convert):
        for tok in _CHAT_STOP_TOKENS:
            if template and tok not in template:
                continue
            tid = convert(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in ids:
                ids.append(tid)
    return ids


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the two-sided Wilson score interval ``(low, high)`` for ``k / n``."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


@dataclass
class EvalSummary:
    """Structured evaluation summary for boxed-answer predictions."""

    accuracy: float
    parse_rate: float
    n: int
    correct: int
    parsed: int
    wilson_ci_95: tuple[float, float]
    by_type: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["wilson_ci_95"] = list(self.wilson_ci_95)
        return payload


def score_predictions(
    predictions: Sequence[str],
    answers: Sequence[Any],
    types: Sequence[str] | None = None,
    *,
    numeric_tol: float = 1e-4,
) -> EvalSummary:
    """Score generated completions against authoritative answers using balanced ``\\boxed{}``."""
    if len(predictions) != len(answers):
        raise ValueError(
            f"predictions ({len(predictions)}) and answers ({len(answers)}) must have equal length."
        )
    if types is not None and len(types) != len(predictions):
        raise ValueError(
            f"types ({len(types)}) and predictions ({len(predictions)}) must have equal length."
        )

    n = len(predictions)
    if n == 0:
        return EvalSummary(
            accuracy=0.0,
            parse_rate=0.0,
            n=0,
            correct=0,
            parsed=0,
            wilson_ci_95=(0.0, 0.0),
            by_type={},
        )

    correct = 0
    parsed = 0
    bucket_total: dict[str, int] = {}
    bucket_correct: dict[str, int] = {}
    bucket_parsed: dict[str, int] = {}

    for idx, (pred_text, gold) in enumerate(zip(predictions, answers, strict=True)):
        boxed = extract_boxed(str(pred_text))
        is_parsed = boxed is not None
        is_correct = is_parsed and answers_match(boxed, gold, numeric_tol=numeric_tol)
        parsed += int(is_parsed)
        correct += int(is_correct)
        if types is not None:
            t = str(types[idx])
            bucket_total[t] = bucket_total.get(t, 0) + 1
            bucket_parsed[t] = bucket_parsed.get(t, 0) + int(is_parsed)
            bucket_correct[t] = bucket_correct.get(t, 0) + int(is_correct)

    by_type = {
        t: {
            "accuracy": bucket_correct[t] / bucket_total[t],
            "parse_rate": bucket_parsed[t] / bucket_total[t],
            "n": bucket_total[t],
            "correct": bucket_correct[t],
        }
        for t in sorted(bucket_total)
    }
    return EvalSummary(
        accuracy=correct / n,
        parse_rate=parsed / n,
        n=n,
        correct=correct,
        parsed=parsed,
        wilson_ci_95=wilson_interval(correct, n),
        by_type=by_type,
    )


def evaluate_model(
    model,
    tokenizer,
    prompts: Sequence[str],
    answers: Sequence[Any],
    types: Sequence[str] | None = None,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
    enable_thinking: bool = True,
    numeric_tol: float = 1e-4,
) -> EvalSummary:
    """Greedy-generate completions for *prompts* and score with :func:`score_predictions`."""
    import torch

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    was_training = bool(getattr(model, "training", False))
    cfg_obj = getattr(model, "config", None)
    prev_use_cache = getattr(cfg_obj, "use_cache", None) if cfg_obj is not None else None
    if cfg_obj is not None and prev_use_cache is False:
        cfg_obj.use_cache = True
    model.eval()

    predictions: list[str] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                texts = []
                for p in batch_prompts:
                    messages = [{"role": "user", "content": str(p) + prompt_suffix}]
                    try:
                        rendered = tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=enable_thinking,
                        )
                    except TypeError:
                        rendered = tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    texts.append(rendered)
                inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": tokenizer.pad_token_id,
                }
                eos_ids = resolve_eos_token_ids(tokenizer)
                if eos_ids:
                    gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
                out = model.generate(**inputs, **gen_kwargs)
                decoded = tokenizer.batch_decode(
                    out[:, inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                )
                predictions.extend(decoded)
    finally:
        tokenizer.padding_side = prev_padding_side
        if cfg_obj is not None and prev_use_cache is not None:
            cfg_obj.use_cache = prev_use_cache
        if was_training:
            model.train()

    return score_predictions(predictions, answers, types=types, numeric_tol=numeric_tol)
