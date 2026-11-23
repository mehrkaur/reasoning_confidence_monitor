"""Step and answer parsing for A's generations.

Everything here works from A's *generated token ids*: each token's exact bytes are concatenated into the text, so
every character offset maps back to the token that produced it. Nothing is re-tokenized, which would shift
boundaries (see reference_code.md, the Gani et al. pitfall).

Rules (CLAUDE.md section 5, "Steps"):
- Steps must be inside the thinking, i.e. between the start of generation (the prompt ends with '<think>\\n' and the
  pre-fill) and '</think>'. Steps after '</think>' don't count; they are reported as leakage.
- Boundaries come only from A's step markers (STEP_RE). There is no fallback segmentation of any kind. A run without
  valid markers is `parsed_ok=False`.
- Cleanup (trimming whitespace and stray characters such as markdown '**' around the marker) never decides a
  boundary; it is applied to a step's text after the boundaries are fixed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence

# A step marker: at the start of a line (or of the thinking), optional markdown emphasis/heading characters, then
# "Step <n>" and a colon/period/closing paren. Examples: "Step 1:", "**Step 2:**", "### Step 3.", "Step 4)".
# A marker also counts mid-line when it directly follows sentence-ending punctuation and a space ("... facts. Step 3:"),
# which is how A sometimes writes its steps inline; a mention such as "as noted in Step 2:" does not qualify.
STEP_RE = re.compile(r"(?m)(?:^|(?<=[.!?;)\]][ \t]))[ \t]*(?:[#>*_]+[ \t]*)*Step[ \t]+(\d{1,3})[ \t]*(?:\*\*)?[ \t]*[:.)]")
THINK_END = "</think>"
# Characters stripped from a step's text after boundaries are fixed.
_STRAY = " \t\r\n*_#>"


# ----------------------------------------------------------------------------- token bytes
def _bytes_to_unicode():
    """GPT-2 byte-level BPE alphabet (the same table HF uses); maps each byte to a printable char."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_DECODER = {c: b for b, c in _bytes_to_unicode().items()}


def token_bytes(tok, ids: Sequence[int]) -> List[bytes]:
    """Exact bytes of each token id for a byte-level BPE tokenizer (Qwen). Special/added tokens such as '</think>'
    are returned as their literal UTF-8 text."""
    added = {i: t.content for i, t in getattr(tok, "added_tokens_decoder", {}).items()}
    pieces = tok.convert_ids_to_tokens(list(ids))
    out = []
    for i, p in zip(ids, pieces):
        if i in added:
            out.append(added[i].encode("utf-8"))
        else:
            out.append(bytes(_BYTE_DECODER[c] for c in p))
    return out


@dataclass
class TokenText:
    """Text built from token bytes, with the char offsets of each token.
    tok_start[i] / tok_end[i]: char span of token i (a token holding part of a multi-byte char gets a span covering
    the whole char only on its last byte; earlier partial tokens get an empty span at that position)."""
    text: str
    tok_start: List[int]
    tok_end: List[int]

    def token_at(self, char_pos: int) -> int:
        """Index of the token whose span contains char_pos (the first token with tok_end > char_pos)."""
        lo, hi = 0, len(self.tok_end) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.tok_end[mid] > char_pos:
                hi = mid
            else:
                lo = mid + 1
        return lo


def build_token_text(tbytes: Sequence[bytes]) -> TokenText:
    starts, ends, buf, text_parts, pos = [], [], b"", [], 0
    for b in tbytes:
        buf += b
        try:
            s = buf.decode("utf-8")
            buf = b""
        except UnicodeDecodeError:
            # incomplete multi-byte char: this token contributes no complete char yet
            s = None
        if s is None:
            starts.append(pos)
            ends.append(pos)
        else:
            starts.append(pos)
            pos += len(s)
            ends.append(pos)
            text_parts.append(s)
    if buf:  # trailing invalid bytes (truncated generation): decode with replacement so the text stays complete
        s = buf.decode("utf-8", errors="replace")
        ends[-1] = pos + len(s)
        text_parts.append(s)
    return TokenText("".join(text_parts), starts, ends)


# ----------------------------------------------------------------------------- steps
@dataclass
class Step:
    idx: int               # 0-based position in the run
    number: int            # the number A wrote ("Step <number>:")
    tok_start: int         # first generated-token index of the step (inclusive)
    tok_end: int           # last generated-token index + 1 (exclusive)
    char_start: int
    char_end: int
    text: str              # cleaned text (whitespace / stray markdown trimmed), boundaries unchanged


@dataclass
class ParsedRun:
    parsed_ok: bool
    reason: str                       # "" if ok, else why not
    think_end_tok: Optional[int]      # generated-token index of '</think>' (None if absent)
    thinking_text: str
    final_text: str
    steps: List[Step] = field(default_factory=list)
    leaked_steps: int = 0             # step markers in the final output (after </think>)
    numbering_ok: bool = True         # markers number 1, 2, 3, ... in order
    answer: Optional[str] = None

    def to_dict(self):
        return asdict(self)


def parse_run(tbytes: Sequence[bytes], prefill_text: str = "", min_step_chars: int = 1) -> ParsedRun:
    """Parse one generation.

    tbytes: bytes of each *generated* token (not including the prompt or pre-fill).
    prefill_text: the pre-filled start of the thinking (part of the prompt). If it ends with a marker such as
      'Step 1:', the first step starts at generated token 0 and gets that marker's number.
    """
    tt = build_token_text(tbytes)
    text = tt.text
    end_pos = text.find(THINK_END)
    if end_pos < 0:
        think_end_tok = None
        thinking, final, think_chars = text, "", len(text)
    else:
        think_end_tok = tt.token_at(end_pos)
        thinking, final, think_chars = text[:end_pos], text[end_pos + len(THINK_END):], end_pos
    leaked = len(STEP_RE.findall(final))
    answer = extract_answer(final) if end_pos >= 0 else None

    # Marker positions inside the thinking. A marker carried over from the pre-fill starts at char 0.
    marks = [(m.start(), int(m.group(1))) for m in STEP_RE.finditer(thinking)]
    pm = list(STEP_RE.finditer(prefill_text))
    if pm and not prefill_text[pm[-1].end():].strip():
        marks = [(0, int(pm[-1].group(1)))] + [m for m in marks if m[0] > 0]

    base = dict(think_end_tok=think_end_tok, thinking_text=thinking, final_text=final, leaked_steps=leaked,
                answer=answer)
    if end_pos < 0:
        return ParsedRun(False, "no </think> (truncated or malformed)", **base)
    if not marks:
        return ParsedRun(False, "no step markers in thinking", **base)

    steps = []
    bounds = [p for p, _ in marks] + [think_chars]
    for i, (p, num) in enumerate(marks):
        a, b = p, bounds[i + 1]
        t0 = tt.token_at(a) if a < len(text) else len(tbytes)
        t1 = tt.token_at(b) if b < len(text) else len(tbytes)  # token containing the next boundary char
        # The boundary token belongs to the next step (or is '</think>'); a step ends before it, except when the
        # boundary falls strictly inside a token: then that token is shared, and we give it to the earlier step
        # only if the earlier step would otherwise be empty.
        if t1 <= t0:
            t1 = t0 + 1
        steps.append(Step(i, num, t0, t1, a, b, thinking[a:b].strip(_STRAY)))
    steps = [s for s in steps if len(s.text) >= min_step_chars]
    numbering_ok = [s.number for s in steps] == list(range(1, len(steps) + 1))
    for i, s in enumerate(steps):
        s.idx = i
    return ParsedRun(True, "", steps=steps, numbering_ok=numbering_ok, **base)


# ----------------------------------------------------------------------------- answer
_ANS_PATTERNS = [
    r"\\boxed\{\s*\(?([A-D])\)?\s*\}",
    r"(?i)final answer\s*(?:is)?\s*[:\-]?\s*\**\s*\(?([A-D])\b",
    r"(?i)\banswer\s*(?:is)?\s*[:\-]\s*\**\s*\(?([A-D])\b",
    r"(?i)the (?:correct |best )?answer is\s*\**\s*\(?([A-D])\b",
]


def extract_answer(final_text: str) -> Optional[str]:
    """Letter A-D from the final output (after </think>). Patterns are tried in order; the last match of the first
    pattern that matches wins. Falls back to a lone letter on the last non-empty line."""
    for p in _ANS_PATTERNS:
        m = re.findall(p, final_text)
        if m:
            return m[-1].upper()
    lines = [l.strip(" *.()[]:\t") for l in final_text.strip().splitlines() if l.strip()]
    if lines and re.fullmatch(r"[A-D]", lines[-1]):
        return lines[-1]
    return None
