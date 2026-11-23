"""CPU tests for src/forced.py (plan section 4.4). The GPU checks (last step vs the recorded answer distribution,
letter mass, missing letters, exact vs RT-faithful) are in scripts/dev_checks.py on the cached forced answers.
Run: pytest -q -p no:cacheprovider tests/test_forced.py (from final_experiment/)."""
import glob
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import arun, forced as F, prompts as P  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")
TUNING = [f"{ROOT}/cache/tuning/v9fp_medium_16384", f"{ROOT}/cache/tuning/v9_medium_16384"]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def test_suffix_and_letter_ids(tok):
    assert F.suffix_ids(tok) == [248069, 271, 15666, 25]
    sp, bare = F.letter_ids(tok)
    assert sp == [357, 417, 351, 414] and bare == [32, 33, 34, 35]
    from src import probe as PR
    assert PR.LETTER_IDS == tuple(sp + bare)          # the probe's letter tokens are the same ids


def test_aggregate_variants_add_up():
    lp = [math.log(0.3), math.log(0.1), math.log(0.05), -math.inf, math.log(0.2), -math.inf, math.log(0.05), -math.inf]
    a = F.aggregate_exact(lp)
    assert a["mass"] == pytest.approx(0.7)
    assert a["p"] == pytest.approx(np.array([0.5, 0.1, 0.1, 0.0]) / 0.7)
    assert a["p"].sum() == pytest.approx(1.0) and a["p"][3] == 0.0 and a["all_missing"] == 0


def test_aggregate_all_missing_is_nan_and_flagged():
    a = F.aggregate_exact([-math.inf] * 8)
    assert a["all_missing"] == 1 and np.all(np.isnan(a["p"])) and a["mass"] == 0.0


def test_aggregate_rt():
    letter_of = {357: "A", 417: "B", 351: "C", 414: "D", 32: "A", 33: "B", 34: "C", 35: "D", 999: None}
    r = F.aggregate_rt([357, 999, 32, 417], [math.log(0.5), math.log(0.3), math.log(0.1), math.log(0.05)], letter_of)
    assert r["n_letters"] == 2
    assert r["p"][0] == pytest.approx(0.6 / 0.65, rel=1e-6) and r["p"][1] == pytest.approx(0.05 / 0.65, rel=1e-6)
    assert r["p"][2] < 1e-40 and r["p"].sum() == pytest.approx(1.0)       # missing letters get -100 (RT)
    r0 = F.aggregate_rt([999], [0.0], letter_of)
    assert r0["n_letters"] == 0 and r0["p"] == pytest.approx(np.full(4, 0.25))


def _tuning_runs():
    for d in TUNING:
        for f in sorted(glob.glob(f"{d}/*_*.json")):
            if f.endswith("variant.json"):
                continue
            r = json.load(open(f))
            yield d, r, arun.load_tokens(f[:-5] + ".npz")


def test_forced_prompts_decode_on_tuning_traces(tok):
    n_runs = n_prompts = 0
    bad = []
    for d, r, z in _tuning_runs():
        ps = F.step_prompts(tok, r, z)
        if not r["parsed_ok"]:
            assert ps == []
            continue
        assert len(ps) == len(r["steps"])
        n_prompt = r["n_prompt_tokens"]
        for k, p in enumerate(ps):
            assert len(p) == n_prompt + r["steps"][k]["tok_end"] + 4
            b = F.check_prompt(tok, r, p, k, n_prompt)
            if b:
                bad.append((d, r["uid"], r["condition"], k, b))
            n_prompts += 1
        # the last step's prompt is exactly A's own answer context (pre-filled reply runs)
        if "fp" in r["variant"]:
            te = r["think_end_tok"]
            own = tok(r["prompt_text"], add_special_tokens=False)["input_ids"] + z["gen_ids"][: te + 4].tolist()
            assert ps[-1] == own
        n_runs += 1
    print(f"\n[forced] {n_runs} runs, {n_prompts} prompts, {len(bad)} decode mismatches")
    assert not bad, bad[:5]
    assert n_prompts > 2000


def test_recorded_answer_dist_on_prefilled_runs(tok):
    n = 0
    for d, r, z in _tuning_runs():
        if "fp" not in r["variant"]:
            assert F.recorded_answer_dist(tok, r, z) is None
            continue
        p = F.recorded_answer_dist(tok, r, z)
        assert p is not None and p.sum() == pytest.approx(1.0)
        assert P.LETTERS[int(np.argmax(p))] == r["answer"]
        n += 1
    assert n == 90
