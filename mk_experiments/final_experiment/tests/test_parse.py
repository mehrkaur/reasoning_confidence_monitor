"""Unit tests for src/parse.py on synthetic traces, tokenized with A's real tokenizer.
Run: pytest -q tests/test_parse.py (from final_experiment/). Uses only the tokenizer (no GPU)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import parse  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def gen(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids, parse.token_bytes(tok, ids)


def check_spans(tok, ids, pr):
    """Decoding each step's token span reproduces its text, apart from cleanup whitespace/markdown."""
    for s in pr.steps:
        dec = tok.decode(ids[s.tok_start:s.tok_end], skip_special_tokens=False)
        assert dec.strip(parse._STRAY) == s.text, (dec, s.text)


def test_token_bytes_roundtrip(tok):
    text = "Step 1: Ünïcödé — “quotes” 中文 émoji 🙂.\n\nStep 2: done.</think>\n\nAnswer: B"
    ids, tb = gen(tok, text)
    assert b"".join(tb).decode("utf-8") == text
    tt = parse.build_token_text(tb)
    assert tt.text == text
    assert tok.decode(ids, skip_special_tokens=False) == text


def test_basic_with_prefill(tok):
    # The pre-fill ends with "Step 1:", so generation starts inside step 1.
    text = " Identify the issue: hearsay.\n\nStep 2: Apply the rule to the facts.\n\nStep 3: Answer is D.\n</think>\n\nAnswer: D"
    ids, tb = gen(tok, text)
    pr = parse.parse_run(tb, prefill_text="I should think in discrete steps.\n\nStep 1:")
    assert pr.parsed_ok and [s.number for s in pr.steps] == [1, 2, 3] and pr.numbering_ok
    assert pr.steps[0].tok_start == 0
    assert pr.steps[0].text == "Identify the issue: hearsay."
    assert pr.steps[1].text.startswith("Step 2:")
    assert pr.answer == "D" and pr.leaked_steps == 0
    assert pr.steps[-1].tok_end <= pr.think_end_tok
    check_spans(tok, ids, pr)


def test_markdown_markers(tok):
    text = "**Step 1:** issue\n### Step 2. rule\n  Step 3) apply\n</think>\nAnswer: A"
    ids, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert [s.number for s in pr.steps] == [1, 2, 3]
    assert pr.steps[0].text.startswith("Step 1:")
    check_spans(tok, ids, pr)


def test_no_markers_is_unparsed_no_fallback(tok):
    text = "First I think about it.\n\nWait, maybe not.\n\nSo the answer is B.\n</think>\nAnswer: B"
    _, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert not pr.parsed_ok and pr.steps == [] and pr.answer == "B"


def test_truncated_no_think_end(tok):
    text = "Step 1: issue\n\nStep 2: rule and then the model ran out of tok"
    _, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert not pr.parsed_ok and "think" in pr.reason and pr.answer is None


def test_leakage_counted_and_not_steps(tok):
    text = "Step 1: issue\n\nStep 2: rule\n</think>\n\nStep 1: The issue is X.\nStep 2: So.\nAnswer: C"
    ids, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert pr.parsed_ok and len(pr.steps) == 2 and pr.leaked_steps == 2 and pr.answer == "C"
    check_spans(tok, ids, pr)


def test_mid_line_step_mention_is_not_a_boundary(tok):
    text = "Step 1: As noted in Step 2: no wait. I recall step 3 of the test.\n\nStep 2: ok\n</think>\nAnswer: A"
    ids, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert [s.number for s in pr.steps] == [1, 2]
    check_spans(tok, ids, pr)


def test_bad_numbering_flagged(tok):
    text = "Step 1: a\n\nStep 3: b\n\nStep 2: c\n</think>\nAnswer: A"
    _, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert pr.parsed_ok and not pr.numbering_ok


def test_answer_extraction():
    ea = parse.extract_answer
    assert ea("\n\nAnswer: B") == "B"
    assert ea("The answer is **(C)**.") == "C"
    assert ea("\\boxed{D}") == "D"
    assert ea("Final Answer: A") == "A"
    assert ea("\nB\n") == "B"
    assert ea("I am not sure.") is None
    assert ea("Answer: A\n... on reflection, Answer: C") == "C"


# ---------------------------------------------------------------- more edge cases (added after check-in 1)
def test_final_prefill_reply(tok):
    # The approved setting: thinking, </think>, the pre-filled "\n\nAnswer:", then A's sampled " D" and <|im_end|>.
    text = " issue\n\nStep 2: rule\n</think>\n\nAnswer: D<|im_end|>"
    ids, tb = gen(tok, text)
    pr = parse.parse_run(tb, prefill_text="... \"Answer: X\".\n\nStep 1:")
    assert pr.parsed_ok and pr.answer == "D" and [s.number for s in pr.steps] == [1, 2]
    check_spans(tok, ids, pr)


def test_repeated_step1_right_after_prefill_merges(tok):
    # A re-writes "Step 1:" right after the pre-filled "Step 1:": one step 1, not an extra step.
    text = " Step 1: issue\n\nStep 2: rule\n</think>\n\nAnswer: A"
    _, tb = gen(tok, text)
    pr = parse.parse_run(tb, prefill_text="x\n\nStep 1:")
    assert pr.parsed_ok and pr.numbering_ok and [s.number for s in pr.steps] == [1, 2]
    assert pr.steps[0].text == "Step 1: issue"


def test_inline_markers_after_sentence_end(tok):
    text = " The facts. Step 2: The rule applies. Step 3: So D.\n</think>\nAnswer: D"
    ids, tb = gen(tok, text)
    pr = parse.parse_run(tb, prefill_text="x\n\nStep 1:")
    assert [s.number for s in pr.steps] == [1, 2, 3]
    check_spans(tok, ids, pr)


def test_think_end_inside_thinking_text_is_the_boundary(tok):
    # Text after the first </think> is final output even if it contains another "</think>".
    text = "Step 1: a\n</think>\n\nAnswer: B </think>"
    _, tb = gen(tok, text)
    pr = parse.parse_run(tb)
    assert pr.parsed_ok and len(pr.steps) == 1 and pr.answer == "B"


def test_multibyte_split_tokens():
    # A multi-byte char split across two tokens: the first token gets an empty span, nothing is lost.
    tt = parse.build_token_text([b"Step 1: caf", "é".encode()[:1], "é".encode()[1:], b"\n"])
    assert tt.text == "Step 1: café\n" and tt.tok_end[1] == tt.tok_start[1]


# ---------------------------------------------------------------- every cached tuning trace
def _tuning_runs():
    import glob, json
    root = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final") + "/cache/tuning"
    for d in sorted(glob.glob(root + "/v*")):
        v = json.load(open(d + "/variant.json"))
        for f in sorted(glob.glob(d + "/*_*.json")):
            yield d, v, json.load(open(f))


# Screening variants cached before the inline-marker change to STEP_RE (DEV_LOG 23:05): their stored parses
# predate it, so only the structural checks apply to them.
PRE_INLINE_CHANGE = {"v1_medium_16384", "v2_medium_16384", "v3_medium_16384", "v4_medium_16384", "v5_medium_16384"}


def test_all_tuning_traces(tok):
    import numpy as np
    from src import arun
    n = 0
    for d, v, r in _tuning_runs():
        z = arun.load_tokens(f"{d}/{r['uid']}_{r['condition']}.npz")
        ids = z["gen_ids"].tolist()
        pr = parse.parse_run(parse.token_bytes(tok, ids), prefill_text=v["prefill"])
        if os.path.basename(d) not in PRE_INLINE_CHANGE:
            assert [s.__dict__ for s in pr.steps] == r["steps"] and pr.answer == r["answer"], (d, r["uid"])
        check_spans(tok, ids, pr)
        if pr.parsed_ok:
            assert pr.steps[-1].tok_end <= pr.think_end_tok          # steps lie inside the thinking
            assert all(a.tok_end <= b.tok_start for a, b in zip(pr.steps, pr.steps[1:]))  # no overlap
        if v.get("final_prefill") and pr.parsed_ok:
            assert pr.leaked_steps == 0 and pr.answer in "ABCD"
        n += 1
    assert n >= 735, n   # all cached tuning runs (15 settings)
