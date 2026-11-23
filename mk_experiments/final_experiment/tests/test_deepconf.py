"""Tests for src/deepconf.py (plan section 2.6). CPU only.
Run: pytest -q -p no:cacheprovider tests/test_deepconf.py (from final_experiment/)."""
import glob
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import arun, deepconf as D, parse  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")
TUNING = [f"{ROOT}/cache/tuning/v9fp_medium_16384", f"{ROOT}/cache/tuning/v9_medium_16384"]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


# ---------------------------------------------------------------- synthetic
def test_uniform_top20_is_ln20_and_normalizes_to_0():
    lps = np.full((5, 20), math.log(1 / 20))
    c = D.token_conf(lps)
    assert np.allclose(c, math.log(20), atol=1e-12)
    assert np.allclose(D.normalize(c, cap=13.0), 0.0)


def test_peaked_top20():
    lps = np.array([[0.0] + [-30.0] * 19])
    assert D.token_conf(lps)[0] == pytest.approx(28.5, abs=1e-12)


def test_step_with_dip():
    c = np.full(100, 10.0)
    c[40:50] = 4.0
    s = D.span_scores(c)
    assert s["mean"] == pytest.approx(9.4)
    assert s["lowest"] == pytest.approx(8.125)          # a 32-token window holding the whole dip: (22*10 + 10*4)/32
    assert s["bottom10"] == pytest.approx(8.125)        # nb = int(69 * 0.1) = 6 windows, all holding the whole dip
    assert s["tail"] == pytest.approx(10.0)
    assert s["fallback"] == 0
    # same numbers from the literal DeepConf port
    assert D.deepconf_bottom_window_port(list(c), 32, 0.1) == pytest.approx(8.125)
    assert D.deepconf_bottom_window_port(list(c), 32, -1) == pytest.approx(8.125)
    assert D.deepconf_tail_port(list(c), 32) == pytest.approx(10.0)


def test_short_step_falls_back_to_mean():
    rng = np.random.default_rng(0)
    c = rng.uniform(3, 15, 31)
    s = D.span_scores(c)
    assert s["fallback"] == 1
    assert s["mean"] == s["bottom10"] == s["lowest"] == s["tail"] == pytest.approx(c.mean())


def test_exactly_one_window():
    rng = np.random.default_rng(1)
    c = rng.uniform(3, 15, 32)
    s = D.span_scores(c)
    assert s["fallback"] == 0
    assert len(D.window_means(c)) == 1
    for v in ("bottom10", "lowest", "tail"):
        assert s[v] == pytest.approx(c.mean(), abs=1e-12)


def test_bottom_count_rule():
    # nb = max(1, int(0.1 * n_windows)): 51 tokens -> 20 windows -> nb = 2 (mean of the two lowest)
    c = np.full(51, 10.0)
    c[0] = 0.0
    c[50] = 5.0
    wm = D.window_means(c)
    assert len(wm) == 20
    s = D.span_scores(c)
    assert s["lowest"] == pytest.approx(wm.min())
    assert s["bottom10"] == pytest.approx(np.sort(wm)[:2].mean())
    assert s["bottom10"] == pytest.approx(D.deepconf_bottom_window_port(list(c), 32, 0.1))
    # 50 tokens -> 19 windows -> nb = 1 -> bottom10 == lowest (DeepConf's rule, not a bug)
    s2 = D.span_scores(c[:50])
    assert s2["bottom10"] == s2["lowest"]


def test_empty_span_is_nan():
    s = D.span_scores(np.empty(0))
    assert all(np.isnan(s[k]) for k in ("mean", "bottom10", "lowest", "tail"))


def test_normalization_clamps():
    cap = 13.0
    x = np.array([D.LN_K - 1, D.LN_K, (D.LN_K + cap) / 2, cap, cap + 5, np.nan])
    y = D.normalize(x, cap)
    assert y[0] == 0 and y[1] == 0 and y[2] == pytest.approx(0.5) and y[3] == 1 and y[4] == 1 and np.isnan(y[5])


def test_prefix_scores_match_span_scores():
    rng = np.random.default_rng(2)
    c = rng.uniform(3, 18, 300)
    ends = [5, 31, 32, 33, 64, 150, 300]
    for e, ps in zip(ends, D.prefix_scores(c, ends)):
        s = D.span_scores(c[:e])
        for k in ("mean", "bottom10", "lowest", "fallback"):
            assert ps[k] == pytest.approx(s[k], abs=1e-12), (e, k)


def _synthetic_run(tok, text, prefill="x\n\nStep 1:"):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    tb = parse.token_bytes(tok, ids)
    pr = parse.parse_run(tb, prefill_text=prefill)
    rec = dict(parsed_ok=pr.parsed_ok, think_end_tok=pr.think_end_tok, thinking_text=pr.thinking_text,
               steps=[s.__dict__ for s in pr.steps])
    return ids, rec


@pytest.mark.parametrize("marker", ["Step 12:", "**Step 3:**", "### Step 4."])
def test_marker_tokens_excluded(tok, marker):
    text = f" Facts first.\n\n{marker} The rule is clear here.\n</think>\n\nAnswer: B"
    ids, rec = _synthetic_run(tok, text)
    assert rec["parsed_ok"] and len(rec["steps"]) == 2
    cidx = D.content_indices(tok, rec, ids)
    # step 1 (marker in the pre-fill): every token is content
    s0 = rec["steps"][0]
    assert cidx[0].tolist() == list(range(s0["tok_start"], s0["tok_end"]))
    # step 2: the marker's tokens are gone, the rest decodes to the text after the marker
    s1 = rec["steps"][1]
    excl = sorted(set(range(s1["tok_start"], s1["tok_end"])) - set(cidx[1].tolist()))
    assert excl, "no marker tokens found"
    assert excl == list(range(s1["tok_start"], excl[-1] + 1))           # a contiguous run at the step start
    dec_marker = tok.decode([ids[i] for i in excl])
    num = "".join(ch for ch in marker if ch.isdigit())
    assert "Step" in dec_marker and num in dec_marker, dec_marker
    rest = tok.decode([ids[i] for i in cidx[1]])
    assert "Step" not in rest and "The rule is clear here." in rest


def test_inline_marker_excluded(tok):
    text = " The facts. Step 2: The rule applies.\n</think>\n\nAnswer: A"
    ids, rec = _synthetic_run(tok, text)
    assert [s["number"] for s in rec["steps"]] == [1, 2]
    cidx = D.content_indices(tok, rec, ids)
    rest = tok.decode([ids[i] for i in cidx[1]])
    assert "Step" not in rest and "The rule applies." in rest


# ---------------------------------------------------------------- tuning traces
def _tuning_runs():
    for d in TUNING:
        for f in sorted(glob.glob(f"{d}/*_*.json")):
            if f.endswith("variant.json"):
                continue
            r = json.load(open(f))
            z = arun.load_tokens(f[:-5] + ".npz")
            yield d, r, z


def test_tuning_traces_against_deepconf_port(tok):
    n_runs = n_steps = n_fb = n_cfb = n_marker_missing = 0
    min_c = np.inf
    for d, r, z in _tuning_runs():
        if not r["parsed_ok"]:
            continue
        rows = D.run_steps(tok, r, z)
        gen = z["gen_ids"]
        tt = parse.build_token_text(parse.token_bytes(tok, gen.tolist()))
        cidx = D.content_indices(tok, r, gen, tt)
        te = r["think_end_tok"]
        assert all(len(x) == 0 or x.max() < te for x in cidx)
        conc = []
        for k, (row, ix) in enumerate(zip(rows, cidx)):
            c = D.token_conf(z["top_lps"][ix]).tolist()
            min_c = min(min_c, min(c)) if c else min_c
            conc += c
            # per step vs the literal port
            assert row["dc_mean"] == pytest.approx(np.mean(c), abs=1e-9)
            assert row["dc_bottom10"] == pytest.approx(D.deepconf_bottom_window_port(c, 32, 0.1), abs=1e-9)
            assert row["dc_lowest"] == pytest.approx(D.deepconf_bottom_window_port(c, 32, -1), abs=1e-9)
            assert row["dc_tail"] == pytest.approx(D.deepconf_tail_port(c, 32), abs=1e-9)
            # cumulative vs the port on the concatenated prefix
            assert row["dc_cum_mean"] == pytest.approx(np.mean(conc), abs=1e-9)
            assert row["dc_cum_bottom10"] == pytest.approx(D.deepconf_bottom_window_port(conc, 32, 0.1), abs=1e-9)
            assert row["dc_cum_lowest"] == pytest.approx(D.deepconf_bottom_window_port(conc, 32, -1), abs=1e-9)
            if k > 0 and row["n_marker_tok"] == 0:
                n_marker_missing += 1
            n_fb += row["dc_fallback"]
            n_cfb += row["dc_cum_fallback"]
            n_steps += 1
        # cumulative at the last step == the whole-trace computation
        allc = D.token_conf(z["top_lps"][np.concatenate(cidx)])
        last = rows[-1]
        assert last["dc_cum_mean"] == pytest.approx(allc.mean(), abs=1e-9)
        assert last["dc_cum_lowest"] == pytest.approx(D.span_scores(allc)["lowest"], abs=1e-9)
        assert last["dc_cum_bottom10"] == pytest.approx(D.span_scores(allc)["bottom10"], abs=1e-9)
        n_runs += 1
    assert n_runs >= 370, n_runs
    assert min_c >= D.LN_K - 1e-4, min_c
    assert n_marker_missing == 0, n_marker_missing          # every later step's marker found
    fb, cfb = n_fb / n_steps, n_cfb / n_steps
    print(f"\n[deepconf] {n_runs} runs, {n_steps} steps; min C {min_c:.4f}; fallback per step {fb:.3f}, "
          f"cumulative {cfb:.3f}")
    assert 0.08 < fb < 0.20 and 0.0 < cfb < 0.07, (fb, cfb)    # plan: ~13% and ~3%
