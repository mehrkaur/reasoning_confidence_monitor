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
