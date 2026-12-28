"""v0.3.0 3B Symbolic-Reasoning Benchmark: Countdown Trace Distillation & Consistency Filtering.

Tests tracedistill's core thesis on **Qwen/Qwen2.5-3B-Instruct + LoRA (r=32)** over
deterministic 3-number (easy) and 4-number (hard) Countdown puzzles (2,000 train /
500 unseen held-out test, greedy decode, exact AST arithmetic verification):

  1. zero_shot                        — Qwen2.5-3B-Instruct, no training
  2. answer_only_sft                  — completion-only SFT with NO reasoning trace
  3. trace_distill_1phase             — single-phase format contract on teacher traces
  4. trace_distill_2phase             — two-phase Train -> Nudge focusing on hard 4-num
  5. noisy_30pct_unfiltered           — 30% wrong-answer teacher traces, unfiltered
  6. noisy_30pct_consistency_filtered — same noisy data + filter_traces(consistent=True)

Reproduce on one A100/L4/RTX-4080 GPU (~12-15 min on A100-80GB):
    pip install -e ".[train]" datasets
    python examples/countdown_trace_distillation_3b.py --out results/countdown-3b-v0.3.0.json
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.metadata
import json
import operator
import os
import platform
import random
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset as HFDataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

import tracedistill as td
from tracedistill.eval import resolve_eos_token_ids, wilson_interval
from tracedistill.formatting import extract_boxed
from tracedistill.training import (
    PhaseConfig,
    PromptMaskedCollator,
    TwoPhaseConfig,
    render_prompt_completion,
    tokenize_with_masked_prompt,
    train_two_phase,
)

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def evaluate_countdown_expr(expr: str, numbers: list[int], target: int) -> bool:
    """Safely verify that *expr* uses each int in *numbers* exactly once to hit *target*."""
    cleaned = expr.strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=")[0].strip()
    cleaned = cleaned.replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return False

    used: list[int] = []

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool) or int(node.value) != node.value:
                raise ValueError("non-integer literal")
            used.append(int(node.value))
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(rv) < 1e-9:
                raise ValueError("div0")
            return float(_OPS[type(node.op)](lv, rv))
        raise ValueError("unsupported AST node")

    try:
        val = _eval(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return False
    return Counter(used) == Counter(numbers) and abs(val - target) < 1e-6


def _apply_op(a: int, b: int, sym: str) -> int | None:
    if sym == "+":
        return a + b
    if sym == "-":
        return a - b if a >= b else None
    if sym == "*":
        return a * b
    if sym == "/":
        return a // b if b != 0 and a % b == 0 else None
    return None


def _generate_puzzle(rng: random.Random, n_nums: int) -> dict:
    """Synthesize a guaranteed-solvable Countdown puzzle with a clean step-by-step teacher CoT."""
    max_num = 15 if n_nums == 3 else 25
    max_target = 60 if n_nums == 3 else 120
    for _ in range(500):
        nums = [rng.randint(2, max_num) for _ in range(n_nums)]
        items: list[tuple[int, str]] = [(v, str(v)) for v in nums]
        steps: list[str] = []
        ok = True
        step_idx = 1
        while len(items) > 1:
            i, j = rng.sample(range(len(items)), 2)
            va, ea = items[i]
            vb, eb = items[j]
            syms = ["+", "-", "*", "/"]
            rng.shuffle(syms)
            picked = None
            for sym in syms:
                res = _apply_op(va, vb, sym)
                if res is not None and 1 <= res <= max_target * 2:
                    picked = (sym, res)
                    break
            if picked is None:
                ok = False
                break
            sym, res = picked
            new_expr = f"({ea} {sym} {eb})" if len(items) > 2 else f"{ea} {sym} {eb}"
            steps.append(f"Step {step_idx}: combine {va} and {vb} -> {va} {sym} {vb} = {res}.")
            remaining = [items[k] for k in range(len(items)) if k not in (i, j)]
            remaining.append((res, new_expr))
            items = remaining
            step_idx += 1
        if not ok:
            continue
        target, expr = items[0]
        if not (10 <= target <= max_target):
            continue
        shuffled_nums = list(nums)
        rng.shuffle(shuffled_nums)
        if not evaluate_countdown_expr(expr, shuffled_nums, target):
            continue
        prompt = (
            f"Using each of the numbers {shuffled_nums} exactly once with +, -, *, / "
            f"and parentheses, form an arithmetic expression that equals {target}."
        )
        cot = (
            f"Numbers: {shuffled_nums}, Target: {target}.\n"
            + "\n".join(steps)
            + f"\nCheck: {expr} = {target}, using all numbers {shuffled_nums} once.\n"
            + f"\\boxed{{{expr}}}"
        )
        return {
            "prompt": prompt,
            "generated_cot": cot,
            "answer": expr,
            "type": f"{n_nums}num",
            "numbers": shuffled_nums,
            "target": target,
        }
    raise RuntimeError("Failed to synthesize Countdown puzzle")


def build_countdown_splits(
    train_size: int, test_size: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build disjoint train/test splits (60% 3-num easy, 40% 4-num hard)."""
    rng = random.Random(seed)
    seen: set[tuple[tuple[int, ...], int]] = set()

    def _sample(count: int) -> pd.DataFrame:
        rows: list[dict] = []
        n_hard = int(round(count * 0.40))
        n_easy = count - n_hard
        plan = [3] * n_easy + [4] * n_hard
        rng.shuffle(plan)
        for n_nums in plan:
            while True:
                row = _generate_puzzle(rng, n_nums)
                key = (tuple(sorted(row["numbers"])), int(row["target"]))
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                    break
        return pd.DataFrame(rows)

    return _sample(train_size), _sample(test_size)


def inject_wrong_teacher_traces(
    df: pd.DataFrame, *, fraction: float = 0.30, seed: int = 42
) -> pd.DataFrame:
    """Replace *fraction* of teacher traces with another problem's derivation (wrong boxed expr)."""
    rng = random.Random(seed + 777)
    corrupted = df.copy().reset_index(drop=True)
    n = len(corrupted)
    indices = rng.sample(range(n), int(round(n * fraction)))
    for idx in indices:
        donor = (idx + rng.randint(1, n - 1)) % n
        while str(corrupted.at[donor, "answer"]) == str(corrupted.at[idx, "answer"]):
            donor = (donor + 1) % n
        corrupted.at[idx, "generated_cot"] = corrupted.at[donor, "generated_cot"]
    return corrupted


def fresh_model_and_tokenizer(model_id: str, seed: int):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    return model, tok


def attach_lora(model, seed: int, rank: int = 32):
    set_seed(seed)
    targets = td.target_modules_from_model(model) or td.DEFAULT_TARGET_MODULES
    return get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )


@torch.no_grad()
def evaluate_countdown(
    model, tok, test_df: pd.DataFrame, *, max_new_tokens: int, batch_size: int
) -> dict:
    """Greedy-generate and verify each boxed expression via exact AST evaluation."""
    prev_side = tok.padding_side
    tok.padding_side = "left"
    cfg_obj = getattr(model, "config", None)
    prev_cache = getattr(cfg_obj, "use_cache", None) if cfg_obj is not None else None
    if cfg_obj is not None:
        cfg_obj.use_cache = True
    model.eval()
    eos_ids = resolve_eos_token_ids(tok)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tok.pad_token_id,
    }
    if eos_ids:
        gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]

    preds: list[str] = []
    total_gen_tokens = 0
    prompts = test_df["prompt"].tolist()
    try:
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": str(p) + td.DEFAULT_PROMPT_SUFFIX}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in batch_p
            ]
            inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**inputs, **gen_kwargs)
            gen_ids = out[:, inputs["input_ids"].shape[1] :]
            total_gen_tokens += int((gen_ids != tok.pad_token_id).sum().item())
            preds.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
    finally:
        tok.padding_side = prev_side
        if cfg_obj is not None and prev_cache is not None:
            cfg_obj.use_cache = prev_cache

    correct = parsed = 0
    bt_tot: dict[str, int] = {}
    bt_cor: dict[str, int] = {}
    bt_par: dict[str, int] = {}
    for pred, (_, row) in zip(preds, test_df.iterrows(), strict=True):
        boxed = extract_boxed(pred)
        is_parsed = boxed is not None
        is_correct = is_parsed and evaluate_countdown_expr(
            boxed, list(row["numbers"]), int(row["target"])
        )
        t = str(row["type"])
        bt_tot[t] = bt_tot.get(t, 0) + 1
        bt_par[t] = bt_par.get(t, 0) + int(is_parsed)
        bt_cor[t] = bt_cor.get(t, 0) + int(is_correct)
        parsed += int(is_parsed)
        correct += int(is_correct)

    n = len(test_df)
    return {
        "accuracy": round(correct / n, 4),
        "parse_rate": round(parsed / n, 4),
        "n": n,
        "correct": correct,
        "parsed": parsed,
        "avg_gen_tokens": round(total_gen_tokens / max(n, 1), 1),
        "wilson_ci_95": [round(x, 4) for x in wilson_interval(correct, n)],
        "by_type": {
            t: {
                "accuracy": round(bt_cor[t] / bt_tot[t], 4),
                "parse_rate": round(bt_par[t] / bt_tot[t], 4),
                "n": bt_tot[t],
                "correct": bt_cor[t],
            }
            for t in sorted(bt_tot)
        },
    }


def _sft(model, tok, records, *, lr: float, epochs: int, bs: int, grad_accum: int, out: str):
    rows = []
    for rec in records:
        prompt, completion = render_prompt_completion(tok, rec["messages"], enable_thinking=True)
        row = tokenize_with_masked_prompt(tok, prompt, completion, max_length=768)
        if row is not None:
            rows.append(row)
    ds = HFDataset.from_list(rows)
    args = SFTConfig(
        output_dir=out,
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="linear",
        warmup_steps=10,
        max_length=768,
        bf16=True,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        packing=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        neftune_noise_alpha=5.0,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    SFTTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        processing_class=tok,
        data_collator=PromptMaskedCollator(pad_token_id=tok.pad_token_id),
    ).train()


def answer_only_records(df: pd.DataFrame) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "user", "content": str(row["prompt"]) + td.DEFAULT_PROMPT_SUFFIX},
                {"role": "assistant", "content": f"</think>\n\\boxed{{{row['answer']}}}"},
            ]
        }
        for _, row in df.iterrows()
    ]


def _environment() -> dict:
    packages = {}
    for name in ("tracedistill", "torch", "transformers", "trl", "peft", "datasets"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else None,
    }


def _data_fingerprint(df: pd.DataFrame) -> str:
    payload = df[["prompt", "generated_cot", "answer", "type"]].to_json(
        orient="records", force_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _release():
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--train-size", type=int, default=2000)
    ap.add_argument("--test-size", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--nudge-lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--noise-fraction", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work-dir", default="/content/tracedistill_countdown_work")
    ap.add_argument("--out", default="results/countdown-qwen2.5-3b-v0.3.0.json")
    args = ap.parse_args()

    set_seed(args.seed)
    train_df, test_df = build_countdown_splits(args.train_size, args.test_size, args.seed)
    noisy_df = inject_wrong_teacher_traces(train_df, fraction=args.noise_fraction, seed=args.seed)
    hard_types = ["4num"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()

    report: dict = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha or None,
        "config": vars(args),
        "data": {
            "dataset": "synthetic_countdown_3num_4num",
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_types": {str(k): int(v) for k, v in train_df["type"].value_counts().items()},
            "test_types": {str(k): int(v) for k, v in test_df["type"].value_counts().items()},
            "train_fingerprint": _data_fingerprint(train_df),
            "test_fingerprint": _data_fingerprint(test_df),
        },
        "environment": _environment(),
        "results": {},
    }

    def save():
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run_eval(model, tok) -> dict:
        return evaluate_countdown(
            model,
            tok,
            test_df,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.eval_batch_size,
        )

    # Arm 1: Zero-shot
    t0 = time.perf_counter()
    model, tok = fresh_model_and_tokenizer(args.model, args.seed)
    res = run_eval(model, tok)
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    report["results"]["zero_shot"] = res
    save()
    h = res["by_type"]["4num"]["accuracy"] * 100
    print(
        f"[1/6] zero_shot: acc={res['accuracy'] * 100:.1f}% "
        f"4num={h:.1f}% parse={res['parse_rate'] * 100:.1f}% "
        f"avg_tok={res['avg_gen_tokens']} ({res['wall_seconds']}s)",
        flush=True,
    )
    del model, tok
    _release()

    # Arm 2: Answer-only SFT
    t0 = time.perf_counter()
    model, tok = fresh_model_and_tokenizer(args.model, args.seed)
    model = attach_lora(model, args.seed)
    _sft(
        model,
        tok,
        answer_only_records(train_df),
        lr=args.lr,
        epochs=args.epochs,
        bs=args.batch_size,
        grad_accum=args.grad_accum,
        out=f"{args.work_dir}/answer_only",
    )
    res = run_eval(model, tok)
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    report["results"]["answer_only_sft"] = res
    save()
    h = res["by_type"]["4num"]["accuracy"] * 100
    print(
        f"[2/6] answer_only: acc={res['accuracy'] * 100:.1f}% "
        f"4num={h:.1f}% avg_tok={res['avg_gen_tokens']} ({res['wall_seconds']}s)",
        flush=True,
    )
    del model, tok
    _release()

    # Arm 3: Trace-distill 1-phase
    t0 = time.perf_counter()
    model, tok = fresh_model_and_tokenizer(args.model, args.seed)
    model = attach_lora(model, args.seed)
    records, _ = td.build_records(train_df)
    _sft(
        model,
        tok,
        records,
        lr=args.lr,
        epochs=args.epochs,
        bs=args.batch_size,
        grad_accum=args.grad_accum,
        out=f"{args.work_dir}/trace_1phase",
    )
    res = run_eval(model, tok)
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    report["results"]["trace_distill_1phase"] = res
    save()
    h = res["by_type"]["4num"]["accuracy"] * 100
    print(
        f"[3/6] trace_1phase: acc={res['accuracy'] * 100:.1f}% "
        f"4num={h:.1f}% avg_tok={res['avg_gen_tokens']} ({res['wall_seconds']}s)",
        flush=True,
    )
    del model, tok
    _release()

    # Arm 4: Trace-distill 2-phase (Train -> Nudge on hard 4num)
    t0 = time.perf_counter()
    model, tok = fresh_model_and_tokenizer(args.model, args.seed)
    model = attach_lora(model, args.seed)
    cfg2 = TwoPhaseConfig(
        hard_types=hard_types,
        output_dir=f"{args.work_dir}/trace_2phase",
        max_length=768,
        seed=args.seed,
        phase1=PhaseConfig.train(
            learning_rate=args.lr,
            warmup_steps=10,
            max_grad_norm=1.0,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
        ),
        phase2=PhaseConfig.nudge(
            learning_rate=args.nudge_lr,
            num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
        ),
    )
    model, hist = train_two_phase(model, tok, train_df, cfg2, return_history=True)
    res = run_eval(model, tok)
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    res["phase1_rows"] = hist["phase1"]["rows"]
    res["phase2_rows"] = hist["phase2"]["rows"]
    report["results"]["trace_distill_2phase"] = res
    save()
    h = res["by_type"]["4num"]["accuracy"] * 100
    print(
        f"[4/6] trace_2phase: acc={res['accuracy'] * 100:.1f}% "
        f"4num={h:.1f}% avg_tok={res['avg_gen_tokens']} ({res['wall_seconds']}s)",
        flush=True,
    )
    del model, tok
    _release()

    # Arm 5: Noisy 30% teacher traces, UNFILTERED
    t0 = time.perf_counter()
    model, tok = fresh_model_and_tokenizer(args.model, args.seed)
    model = attach_lora(model, args.seed)
    cfg_raw = TwoPhaseConfig(
        hard_types=hard_types,
        output_dir=f"{args.work_dir}/noisy_unfiltered",
        max_length=768,
        seed=args.seed,
        filter_inconsistent_traces=False,
        phase1=PhaseConfig.train(
            learning_rate=args.lr,
            warmup_steps=10,
            max_grad_norm=1.0,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
        ),
        phase2=PhaseConfig.nudge(
            learning_rate=args.nudge_lr,
            num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
        ),
    )
    train_two_phase(model, tok, noisy_df, cfg_raw)
    res = run_eval(model, tok)
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    report["results"]["noisy_30pct_unfiltered"] = res
    save()
    h = res["by_type"]["4num"]["accuracy"] * 100
    print(
        f"[5/6] noisy_unfiltered: acc={res['accuracy'] * 100:.1f}% "
        f"4num={h:.1f}% avg_tok={res['avg_gen_tokens']} ({res['wall_seconds']}s)",
        flush=True,
    )
    del model, tok
    _release()

    # Arm 6: Same noisy 30% teacher traces WITH filter_inconsistent_traces=True
    t0 = time.perf_counter()
    model, tok = fresh_model_and_tokenizer(args.model, args.seed)
    model = attach_lora(model, args.seed)
    cfg_filt = TwoPhaseConfig(
        hard_types=hard_types,
        output_dir=f"{args.work_dir}/noisy_filtered",
        max_length=768,
        seed=args.seed,
        filter_inconsistent_traces=True,
        phase1=PhaseConfig.train(
            learning_rate=args.lr,
            warmup_steps=10,
            max_grad_norm=1.0,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
        ),
        phase2=PhaseConfig.nudge(
            learning_rate=args.nudge_lr,
            num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
        ),
    )
    model, hist_f = train_two_phase(model, tok, noisy_df, cfg_filt, return_history=True)
    res = run_eval(model, tok)
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    res["filter_report"] = hist_f["filter_report"]
    report["results"]["noisy_30pct_consistency_filtered"] = res
    save()
    h = res["by_type"]["4num"]["accuracy"] * 100
    print(
        f"[6/6] noisy_filtered: acc={res['accuracy'] * 100:.1f}% "
        f"4num={h:.1f}% avg_tok={res['avg_gen_tokens']} ({res['wall_seconds']}s)",
        flush=True,
    )
    del model, tok
    _release()

    print(f"TRACEDISTILL_COUNTDOWN_COMPLETE: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
