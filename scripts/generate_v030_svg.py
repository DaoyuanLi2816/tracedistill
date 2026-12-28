#!/usr/bin/env python3
"""Generate docs/results-countdown-3b.svg from results/countdown-qwen2.5-3b-v0.3.0.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "countdown-qwen2.5-3b-v0.3.0.json"
OUT_PATH = ROOT / "docs" / "results-countdown-3b.svg"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif"


def build_svg(data: dict) -> str:
    w, h = 960, 454
    res = data["results"]
    aria = (
        "tracedistill v0.3.0 Qwen2.5-3B-Instruct 6-arm Countdown study on A100-80GB "
        "(n=500 test): zero-shot 3.4%, answer-only SFT 35.4% (18.9 tok), 1-phase trace "
        "30.4% (96.4% parse), 2-phase trace 30.4% (99.6% parse), 30% noisy unfiltered "
        "27.6%, and 30% noisy consistency-filtered 27.0% (600/600 noisy traces caught, "
        "15.5% faster)."
    )
    subtitle = (
        "A100-80GB · Qwen2.5-3B-Instruct + LoRA · 2,000 train / 500 held-out test "
        "(300 3-num + 200 4-num) · exact AST grading"
    )
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{aria}">',
        f'  <rect width="{w}" height="{h}" rx="14" fill="#f8fafc"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="13" '
        'fill="none" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <text x="26" y="36" font-family="{FONT}" font-size="19" font-weight="700" '
        'fill="#0f172a">tracedistill v0.3.0 — 3B Symbolic Countdown Study (6 Arms)</text>',
        f'  <text x="26" y="58" font-family="{FONT}" font-size="13.5" '
        f'fill="#475569">{subtitle}</text>',
    ]

    # Left panel: Overall Accuracy + Parse Rate across all 6 arms
    lx = 26
    lines.extend(
        [
            f'  <rect x="{lx}" y="76" width="494" height="352" rx="10" '
            'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
            f'  <text x="{lx + 18}" y="104" font-family="{FONT}" font-size="15" '
            'font-weight="700" fill="#0f172a">1. Held-Out Exact Accuracy &amp; Parse Rate</text>',
            f'  <rect x="{lx + 18}" y="115" width="458" height="24" rx="12" fill="#dbeafe"/>',
            f'  <text x="{lx + 247}" y="131" text-anchor="middle" font-family="{FONT}" '
            'font-size="12" font-weight="700" fill="#1d4ed8">'
            "Zero-shot 3.4% → 30.4% trace (99.6% parse) · 35.4% direct</text>",
        ]
    )

    arm_meta = [
        ("zero_shot", "Zero-shot (3B-Instruct)", "#94a3b8"),
        ("answer_only_sft", "Answer-only SFT (19 tok)", "#0f766e"),
        ("trace_distill_1phase", "Trace distill (1-phase)", "#2563eb"),
        ("trace_distill_2phase", "Trace distill (2-phase)", "#1d4ed8"),
        ("noisy_30pct_unfiltered", "30% noisy (unfiltered)", "#d97706"),
        ("noisy_30pct_consistency_filtered", "30% noisy (filtered)", "#7c3aed"),
    ]
    bar_x = lx + 192
    max_scale = 0.45
    max_w = 162.0
    for idx, (akey, label, color) in enumerate(arm_meta):
        y = 158 + idx * 37
        arm = res[akey]
        acc = arm["accuracy"]
        parse = arm["parse_rate"]
        bw = max(4.0, (acc / max_scale) * max_w)
        is_hi = akey in ("answer_only_sft", "trace_distill_2phase")
        weight = "700" if is_hi else "500"
        lbl_fill = "#0f172a" if is_hi else "#334155"
        val_fill = color if akey != "zero_shot" else "#475569"
        lines.append(
            f'  <text x="{lx + 18}" y="{y + 14}" font-family="{FONT}" font-size="12" '
            f'font-weight="{weight}" fill="{lbl_fill}">{label}</text>'
        )
        lines.append(
            f'  <rect x="{bar_x}" y="{y + 1}" width="{bw:.1f}" height="18" rx="4" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{bar_x + bw + 7:.1f}" y="{y + 14}" font-family="{FONT}" '
            f'font-size="11.5" font-weight="700" fill="{val_fill}">'
            f"{acc * 100:.1f}% · {parse * 100:.1f}% parse</text>"
        )

    lines.extend(
        [
            f'  <line x1="{lx + 18}" y1="392" x2="{lx + 476}" y2="392" '
            'stroke="#f1f5f9" stroke-width="1"/>',
            f'  <text x="{lx + 18}" y="412" font-family="{FONT}" font-size="11.5" '
            'fill="#64748b">Scale: 0–45% accuracy · 95% Wilson CI width ~±4.0 pp (n=500)</text>',
        ]
    )

    # Right panel: Diagnostic breakdown (4-num parse gain, token budget, filter_traces stats)
    rx = 538
    lines.extend(
        [
            f'  <rect x="{rx}" y="76" width="396" height="352" rx="10" '
            'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
            f'  <text x="{rx + 18}" y="104" font-family="{FONT}" font-size="15" '
            'font-weight="700" fill="#0f172a">2. Key Diagnostic Takeaways</text>',
            f'  <rect x="{rx + 18}" y="115" width="340" height="24" rx="12" fill="#f3e8ff"/>',
            f'  <text x="{rx + 188}" y="131" text-anchor="middle" font-family="{FONT}" '
            'font-size="12" font-weight="700" fill="#6d28d9">'
            "Honest scope: when traces help vs direct SFT</text>",
        ]
    )

    frep = res["noisy_30pct_consistency_filtered"]["filter_report"]
    cards = [
        (
            "2-Phase Nudge → 99.5% 4-num parse",
            "1-phase 4-num parse: 93.0%  →  2-phase: 99.5% (+6.5 pp)",
            "Same 30.4% accuracy with shorter traces (151.6 vs 154.8 tok)",
            "#eff6ff",
            "#1d4ed8",
        ),
        (
            "Short Symbolic Target Favors Direct SFT",
            "Answer-only SFT: 35.4% (29.0% 4-num) in 18.9 tokens",
            "Contrast w/ GSM8K: traces win +23 pp on scalar word answers",
            "#ecfdf5",
            "#0f766e",
        ),
        (
            f"filter_traces: {frep['dropped_inconsistent']}/600 Bad Traces Caught",
            "100% precision/recall · 15.5% faster wall time (417s vs 494s)",
            "Decoupled re-boxing keeps unfiltered 27.6% vs filtered 27.0%",
            "#faf5ff",
            "#6d28d9",
        ),
    ]
    for idx, (heading, line1, line2, bg, fg) in enumerate(cards):
        cy = 154 + idx * 78
        lines.extend(
            [
                f'  <rect x="{rx + 18}" y="{cy}" width="360" height="68" rx="8" fill="{bg}"/>',
                f'  <text x="{rx + 30}" y="{cy + 22}" font-family="{FONT}" font-size="12.5" '
                f'font-weight="700" fill="{fg}">{heading}</text>',
                f'  <text x="{rx + 30}" y="{cy + 41}" font-family="{FONT}" font-size="11.5" '
                f'fill="#1e293b">{line1}</text>',
                f'  <text x="{rx + 30}" y="{cy + 58}" font-family="{FONT}" font-size="11" '
                f'fill="#475569">{line2}</text>',
            ]
        )

    lines.extend(
        [
            f'  <line x1="{rx + 18}" y1="392" x2="{rx + 378}" y2="392" '
            'stroke="#f1f5f9" stroke-width="1"/>',
            f'  <text x="{rx + 18}" y="412" font-family="{FONT}" font-size="11.5" '
            'fill="#64748b">Full JSON: results/countdown-qwen2.5-3b-v0.3.0.json</text>',
        ]
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    OUT_PATH.write_text(build_svg(data), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
