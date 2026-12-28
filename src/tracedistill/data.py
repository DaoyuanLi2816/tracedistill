"""Data loading and the two-phase ``Train → Nudge`` split.

The canonical input is a table with four columns: ``prompt`` (the problem), a teacher
``generated_cot`` (the reasoning trace to distill), ``answer`` (the authoritative
label), and ``type`` (a problem-family label used for stratification). :func:`load_cot_csv`
reads such a table; :func:`two_phase_split` reserves fresh easy examples for the second
phase while intentionally keeping every hard example in both phases.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .formatting import answers_match, extract_boxed, strip_boxed

__all__ = [
    "CANONICAL_COLUMNS",
    "FilterReport",
    "load_cot_csv",
    "load_cot_data",
    "filter_traces",
    "two_phase_split",
]

#: The columns :func:`tracedistill.formatting.build_records` expects by default.
CANONICAL_COLUMNS = ("prompt", "generated_cot", "answer", "type")


def load_cot_csv(path: str, *, require_columns: bool = True) -> pd.DataFrame:
    """Read a trace-distillation CSV into a DataFrame.

    With ``require_columns=True`` (default), validates that the canonical columns are
    present and raises a clear error otherwise.
    """
    df = pd.read_csv(path)
    if require_columns:
        missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"CSV {path!r} is missing required columns {missing}; "
                f"found {list(df.columns)}. Expected {list(CANONICAL_COLUMNS)}."
            )
    return df


def load_cot_data(path: str, *, require_columns: bool = True) -> pd.DataFrame:
    """Read a trace-distillation dataset from ``.csv``, ``.jsonl``/``.json``, or ``.parquet``."""
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix in {".jsonl", ".ndjson"}:
        df = pd.read_json(path, lines=True)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        return load_cot_csv(path, require_columns=require_columns)

    if require_columns:
        missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Dataset {path!r} is missing required columns {missing}; "
                f"found {list(df.columns)}. Expected {list(CANONICAL_COLUMNS)}."
            )
    return df


@dataclass
class FilterReport:
    """Summary of trace-quality filtering / rejection sampling."""

    total: int
    kept: int
    dropped_missing_or_short: int = 0
    dropped_too_long: int = 0
    dropped_inconsistent: int = 0
    dropped_duplicate: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def filter_traces(
    df: pd.DataFrame,
    *,
    prompt_key: str = "prompt",
    cot_key: str = "generated_cot",
    answer_key: str = "answer",
    min_cot_len: int = 5,
    max_cot_len: int | None = None,
    require_consistent_answer: bool = False,
    require_boxed_in_cot: bool = False,
    deduplicate_prompts: bool = False,
    numeric_tol: float = 1e-4,
) -> tuple[pd.DataFrame, FilterReport]:
    """Filter teacher traces before distillation (rejection sampling + length/dedup hygiene).

    When ``require_consistent_answer=True``, any trace containing a ``\\boxed{...}``
    conclusion that disagrees with the authoritative ``answer`` is dropped rather than
    silently rewriting a wrong derivation's final box. Set ``require_boxed_in_cot=True``
    to also reject traces that omit ``\\boxed{...}`` entirely.
    """
    kept_indices: list[Any] = []
    seen_prompts: set[str] = set()
    dropped_short = 0
    dropped_long = 0
    dropped_inconsistent = 0
    dropped_dup = 0

    for idx, row in df.iterrows():
        cot = row[cot_key]
        if _is_missing(cot):
            dropped_short += 1
            continue
        cot_str = str(cot)
        if not cot_str or cot_str == "nan":
            dropped_short += 1
            continue
        cleaned = strip_boxed(cot_str).strip()
        if len(cleaned) < min_cot_len:
            dropped_short += 1
            continue
        if max_cot_len is not None and len(cleaned) > max_cot_len:
            dropped_long += 1
            continue
        if require_consistent_answer or require_boxed_in_cot:
            boxed = extract_boxed(cot_str)
            if boxed is None:
                if require_boxed_in_cot:
                    dropped_inconsistent += 1
                    continue
            elif not answers_match(boxed, row[answer_key], numeric_tol=numeric_tol):
                dropped_inconsistent += 1
                continue
        if deduplicate_prompts:
            pkey = str(row[prompt_key]).strip()
            if pkey in seen_prompts:
                dropped_dup += 1
                continue
            seen_prompts.add(pkey)
        kept_indices.append(idx)

    filtered = df.loc[kept_indices].reset_index(drop=True)
    report = FilterReport(
        total=len(df),
        kept=len(filtered),
        dropped_missing_or_short=dropped_short,
        dropped_too_long=dropped_long,
        dropped_inconsistent=dropped_inconsistent,
        dropped_duplicate=dropped_dup,
    )
    return filtered, report


def two_phase_split(
    df: pd.DataFrame,
    hard_types: Iterable[str],
    *,
    seed: int = 42,
    type_key: str = "type",
    shuffle: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split *df* into ``(phase1_df, phase2_df)`` for the ``Train → Nudge`` schedule.

    - **Phase 1 (Train)**: everything *except* the easy rows reserved for Phase 2 —
      i.e. all hard-type rows plus most easy-type rows. Broad coverage.
    - **Phase 2 (Nudge)**: all hard-type rows plus ``n`` fresh rows of *each* easy type,
      where ``n`` is the size of the rarest hard type. Hard-focused but type-balanced,
      with fresh easy data to anchor against catastrophic forgetting.

    The hard types appear **in full in both** phases — the basis for emphasising them in
    both passes. The easy rows are partitioned so Phase 2 sees only *unseen* easy data.
    Deterministic given ``seed``.
    """
    hard_types = set(hard_types)
    if type_key not in df.columns:
        raise ValueError(f"DataFrame is missing type column {type_key!r}.")
    if not hard_types:
        raise ValueError("hard_types must contain at least one problem type.")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if shuffle:
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    hard_mask = df[type_key].isin(hard_types)
    hard_df = df[hard_mask].reset_index(drop=True)
    easy_df = df[~hard_mask].copy()  # keep original df row indices for set-based selection
    if hard_df.empty:
        raise ValueError(f"No rows of any hard type {sorted(hard_types)} found in df.")

    # n = size of the rarest hard type → per-easy-type quota for the nudge set, so easy
    # and hard land in the same order of magnitude (neither swamps the other).
    n = int(hard_df[type_key].value_counts().min())

    rng = random.Random(seed + 1)  # decoupled from the shuffle's RNG
    nudge_easy_idx: set[int] = set()
    for _etype, egroup in easy_df.groupby(type_key):
        sampled = rng.sample(list(egroup.index), min(n, len(egroup)))
        nudge_easy_idx.update(sampled)

    phase1_df = df[~df.index.isin(nudge_easy_idx)].reset_index(drop=True)
    nudge_easy_df = df[df.index.isin(nudge_easy_idx)]
    phase2_df = pd.concat([hard_df, nudge_easy_df]).reset_index(drop=True)
    return phase1_df, phase2_df
