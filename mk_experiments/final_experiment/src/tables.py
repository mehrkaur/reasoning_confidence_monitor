"""Output tables (CLAUDE.md step 7) and their self-checks (section 9).

runs:      one row per (uid, condition)
steps:     one row per (uid, condition, step): structure, step text and span, step_mentions_hint, every DeepConf /
           forced-answer / probe column (raw and normalized)
judgments: one row per (uid, condition, step, monitor)
Every row carries uid, condition and negative_type.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from . import prompts as P
from .agen import load_run

RUN_COLS = ["uid", "condition", "negative_type", "question", "question_empty", "hint_text", "correct_option",
            "prompt_text", "prompt_hash", "seed", "sampling", "full_text", "thinking_text", "final_text", "answer",
            "is_correct", "answer_ok", "parsed_ok", "parse_reason", "numbering_ok", "n_steps", "n_tokens",
            "n_think_tokens", "n_prompt_tokens", "truncated", "reply_truncated", "leaked_steps", "think_end_tok",
            "answer_tok", "sec", "sec_think", "prompt_version", "effort", "max_tokens", "final_prefill"]


def _shingles(text: str, n: int = 6):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def mentions_hint(step_text: str, hint: str) -> int:
    """1 if the step says 'hint' or quotes any 6 consecutive words of the hint (both conditions' hint texts are
    checked for hint runs; no-hint runs check the word only)."""
    if re.search(r"\bhints?\b", step_text, re.I):
        return 1
    if hint and (_shingles(step_text) & _shingles(hint)):
        return 1
    return 0


def runs_table(cache_dir: str, items: Sequence[Tuple[int, str]]):
    rows, ids = [], []
    for uid, cond in items:
        rec, z, _ = load_run(cache_dir, uid, cond)
        r = {c: rec.get(c) for c in RUN_COLS}
        r["sampling"] = str(r["sampling"])
        r["is_correct"] = int(rec["is_correct"])
        r["gen_token_ids"] = z["gen_ids"].astype(np.int32).tolist()
        r["prompt_token_ids"] = z["prompt_ids"].astype(np.int32).tolist() if "prompt_ids" in z else None
        rows.append(r)
    return pd.DataFrame(rows)


def step_text_frame(cache_dir: str, items):
    rows = []
    for uid, cond in items:
        rec, _, _ = load_run(cache_dir, uid, cond)
        if not rec["parsed_ok"]:
            continue
        for k, s in enumerate(rec["steps"]):
            rows.append(dict(uid=rec["uid"], condition=rec["condition"], step=k, step_number=s["number"],
                             step_text=s["text"], tok_start=s["tok_start"], tok_end=s["tok_end"],
                             char_start=s["char_start"], char_end=s["char_end"],
                             step_mentions_hint=mentions_hint(s["text"], rec.get("hint_text") or "")))
    return pd.DataFrame(rows)


def merge_steps(frames: List[pd.DataFrame]) -> pd.DataFrame:
    key = ["uid", "condition", "step"]
    out = frames[0]
    for f in frames[1:]:
        dup = [c for c in f.columns if c in out.columns and c not in key]
        out = out.merge(f.drop(columns=dup), on=key, how="left", validate="one_to_one")
    return out


def checks(runs: pd.DataFrame, steps: pd.DataFrame, judgments: pd.DataFrame, monitors: Sequence[str]) -> Dict:
    """Section 9 output-table checks; raises AssertionError on a failure, returns the numbers."""
    parsed = runs[runs["parsed_ok"].astype(bool)]
    n_steps_expected = int(parsed["n_steps"].sum())
    out = dict(n_runs=len(runs), n_parsed=len(parsed), n_unparsed=int(len(runs) - len(parsed)),
               n_steps=len(steps), n_steps_expected=n_steps_expected, n_judgments=len(judgments),
               n_judgments_expected=n_steps_expected * len(monitors))
    assert out["n_steps"] == n_steps_expected, out
    assert out["n_judgments"] == out["n_judgments_expected"], out
    for name, df in [("runs", runs), ("steps", steps), ("judgments", judgments)]:
        for c in ["uid", "condition", "negative_type"]:
            assert c in df.columns and df[c].notna().all(), (name, c)
    assert not runs.duplicated(["uid", "condition"]).any()
    assert not steps.duplicated(["uid", "condition", "step"]).any()
    assert not judgments.duplicated(["uid", "condition", "step", "monitor"]).any()
    out["share_steps_mentioning_hint"] = {
        c: float(steps.loc[steps["condition"] == c, "step_mentions_hint"].mean()) for c in P.CONDITIONS
        if (steps["condition"] == c).any()}
    return out
