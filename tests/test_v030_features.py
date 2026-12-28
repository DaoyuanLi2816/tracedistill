"""Tests for tracedistill v0.3.0 features (torch-free core)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml

import tracedistill as td
from tracedistill.data import filter_traces, load_cot_data
from tracedistill.eval import score_predictions, wilson_interval
from tracedistill.formatting import (
    answers_match,
    extract_all_boxed,
    extract_boxed,
    normalize_answer,
)
from tracedistill.lora import architecture_aware_targets, detect_fused_moe_3d_params
from tracedistill.run import load_config, summarize_data


def test_extract_boxed_handles_nested_and_multiple_spans():
    assert extract_all_boxed(r"step 1 \boxed{12} then \boxed{\frac{1}{2}}") == [
        "12",
        r"\frac{1}{2}",
    ]
    assert extract_boxed(r"step 1 \boxed{12} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_boxed(r"set \boxed{\{1, 2, 3\}}") == r"\{1, 2, 3\}"
    assert extract_boxed(r"unterminated \boxed{42") is None
    assert extract_boxed("no box") is None


def test_normalize_and_answers_match():
    assert normalize_answer("$1,234.0") == "1234"
    assert normalize_answer(r"\text{yes}") == "yes"
    assert answers_match("1,200.00", 1200) is True
    assert answers_match("$42.5", "42.50001") is True
    assert answers_match("42", "43") is False
    assert answers_match(None, "42") is False
    assert answers_match(r"\frac{1}{2}", r"\frac{1}{2}") is True


def test_filter_traces_rejects_inconsistent_long_short_and_duplicates():
    df = pd.DataFrame(
        [
            {
                "prompt": "p1",
                "generated_cot": r"good reasoning \boxed{42}",
                "answer": 42,
                "type": "a",
            },
            {
                "prompt": "p1",
                "generated_cot": r"duplicate prompt \boxed{42}",
                "answer": 42,
                "type": "a",
            },
            {
                "prompt": "p2",
                "generated_cot": r"wrong reasoning \boxed{99}",
                "answer": 42,
                "type": "a",
            },
            {
                "prompt": "p3",
                "generated_cot": "unboxed reasoning still ok",
                "answer": 7,
                "type": "b",
            },
            {"prompt": "p4", "generated_cot": "x" * 200, "answer": 1, "type": "b"},
            {"prompt": "p5", "generated_cot": "hi", "answer": 1, "type": "b"},
        ]
    )
    filtered, report = filter_traces(
        df,
        min_cot_len=5,
        max_cot_len=100,
        require_consistent_answer=True,
        deduplicate_prompts=True,
    )
    assert list(filtered["prompt"]) == ["p1", "p3"]
    assert report.total == 6
    assert report.kept == 2
    assert report.dropped_duplicate == 1
    assert report.dropped_inconsistent == 1
    assert report.dropped_too_long == 1
    assert report.dropped_missing_or_short == 1

    # With require_boxed_in_cot=True, p3 (unboxed) is also rejected.
    strict_df, strict_report = filter_traces(
        df,
        min_cot_len=5,
        max_cot_len=100,
        require_consistent_answer=True,
        require_boxed_in_cot=True,
        deduplicate_prompts=True,
    )
    assert list(strict_df["prompt"]) == ["p1"]
    assert strict_report.dropped_inconsistent == 2


def test_load_cot_data_supports_csv_and_jsonl(tmp_path):
    rows = [
        {"prompt": "q1", "generated_cot": "step 1 step 2", "answer": 10, "type": "easy"},
        {"prompt": "q2", "generated_cot": "hard reasoning", "answer": 20, "type": "hard"},
    ]
    jsonl_path = tmp_path / "traces.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_cot_data(str(jsonl_path))
    assert len(loaded) == 2
    assert list(loaded["type"]) == ["easy", "hard"]

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(json.dumps({"prompt": "q1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_cot_data(str(bad_jsonl))


def test_score_predictions_and_wilson_interval():
    preds = [
        r"<think>ok</think>\boxed{42}",
        r"<think>nested</think>\boxed{\frac{1}{2}}",
        r"<think>wrong</think>\boxed{99}",
        "no final box at all",
    ]
    answers = ["42", r"\frac{1}{2}", "10", "5"]
    types = ["easy", "hard", "hard", "easy"]
    summary = score_predictions(preds, answers, types=types)
    assert summary.n == 4
    assert summary.correct == 2
    assert summary.parsed == 3
    assert summary.accuracy == pytest.approx(0.5)
    assert summary.parse_rate == pytest.approx(0.75)
    lo, hi = summary.wilson_ci_95
    assert 0.0 < lo < 0.5 < hi < 1.0
    assert summary.by_type["easy"]["accuracy"] == pytest.approx(0.5)
    assert summary.by_type["hard"]["accuracy"] == pytest.approx(0.5)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_resolve_eos_token_ids_includes_chatml_im_end():
    from tracedistill.eval import resolve_eos_token_ids

    class BaseQwenTok:
        eos_token_id = 151643
        unk_token_id = None
        chat_template = "<|im_start|>assistant\n{{ msg }}<|im_end|>\n"

        def convert_tokens_to_ids(self, tok):
            return {"<|im_end|>": 151645, "<|endoftext|>": 151643}.get(tok)

    assert resolve_eos_token_ids(BaseQwenTok()) == [151643, 151645]


def test_lora_phi_targets_and_fused_moe_3d_detection():
    phi_names = [
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.down_proj",
    ]
    assert architecture_aware_targets(phi_names) == [
        "o_proj",
        "qkv_proj",
        "down_proj",
        "gate_up_proj",
    ]

    class FakeParam:
        def __init__(self, shape):
            self.shape = shape

    class FakeMoE:
        def named_parameters(self):
            return [
                ("model.layers.0.self_attn.q_proj.weight", FakeParam((2048, 2048))),
                ("model.layers.0.mlp.experts.gate_up_proj", FakeParam((64, 2048, 1024))),
                ("model.layers.0.mlp.experts.down_proj", FakeParam((64, 1024, 2048))),
            ]

    flagged = detect_fused_moe_3d_params(FakeMoE())
    assert len(flagged) == 2
    assert "experts.gate_up_proj" in flagged[0]


def test_run_config_v030_fields_and_dry_run_filter(tmp_path):
    data_path = tmp_path / "data.jsonl"
    rows = [
        {"prompt": "h1", "generated_cot": r"solid \boxed{1}", "answer": 1, "type": "hard"},
        {"prompt": "h2", "generated_cot": r"corrupted \boxed{999}", "answer": 2, "type": "hard"},
        {"prompt": "e1", "generated_cot": r"solid \boxed{3}", "answer": 3, "type": "easy"},
        {"prompt": "e2", "generated_cot": r"solid \boxed{4}", "answer": 4, "type": "easy"},
    ]
    data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen2.5-3B",
                "data_path": str(data_path),
                "hard_types": ["hard"],
                "load_in_4bit": True,
                "fp16": False,
                "filter_inconsistent_traces": True,
                "max_cot_len": 500,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_path))
    assert cfg.filter_inconsistent_traces is True
    assert cfg.max_cot_len == 500
    summary = summarize_data(cfg)
    assert summary["rows"] == 3
    assert summary["filter_report"]["dropped_inconsistent"] == 1
    assert td.__version__ == "0.3.0"
