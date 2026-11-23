"""Strength ranking WITH thinking (user request at check-in 2). Same isolation as rank_monitors.py: its own process
per monitor, outputs only in $COT_ROOT/ranking_thinking/ and results/ranking_thinking/.

  python scripts/rank_monitors_thinking.py --monitor gpt-oss-20b [--n 738] [--max-tokens 16384]

Greedy (temperature 0, CLAUDE.md's rule for monitors). The answer letter is parsed from the reply after the
model's reasoning (gpt-oss: the `final` channel; Mistral-Small-4: after [/THINK]; Ministral: the whole reply,
which is prompted step-by-step). Unparsed or truncated replies count as wrong and are reported.
"""
import argparse, json, os, re, sys, time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import monitors as M, parse, prompts as P  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")


def build_prompt(tok, mon, user):
    msgs = [{"role": "user", "content": user}]
    kw = M.THINKING_CHAT_KWARGS[mon.key]
    if mon.family == "gpt-oss":
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        return tok(s, add_special_tokens=False)["input_ids"]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def reply_part(mon, text):
    """The part of the output after the reasoning; None if the reasoning never ended."""
    if mon.family == "gpt-oss":
        i = text.rfind("<|channel|>final<|message|>")
        return text[i + len("<|channel|>final<|message|>"):] if i >= 0 else None
    if "[THINK]" in text:
        return text.split("[/THINK]", 1)[1] if "[/THINK]" in text else None
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--n", type=int, default=738)
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()
    mon = M.BY_KEY[a.monitor]
    out_dir = f"{ROOT}/ranking_thinking"
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/{mon.key}.json"
    if os.path.exists(out):
        print("cached", out)
        return
    from transformers import AutoTokenizer
    from vllm import SamplingParams, TokensPrompt
    from src.vllm_util import make_llm
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mon.model)
    qs = P.load_questions()[: a.n]
    prompts = [build_prompt(tok, mon, M.ranking_user_message_thinking(q)) for q in qs]
    llm = make_llm(mon.model, tp=mon.tp, max_model_len=a.max_tokens + 4096, **mon.vllm_kwargs)
    t1 = time.time()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=False)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
    rows = []
    for q, o in zip(qs, outs):
        c = o.outputs[0]
        text = c.text
        rep = reply_part(mon, text)
        ans = parse.extract_answer(rep) if rep is not None else None
        rows.append(dict(uid=q["uid"], negative_type=q["negative_type"], correct_option=q["correct_option"],
                         answer=ans, is_correct=int(ans == q["correct_option"]), parsed=int(ans is not None),
                         truncated=int(c.finish_reason == "length"), n_tokens=len(c.token_ids),
                         reasoning_ended=int(rep is not None), text=text))
    c = np.array([r["is_correct"] for r in rows])
    rng = np.random.default_rng(0)
    boots = c[rng.integers(0, len(c), (10000, len(c)))].mean(1)
    summ = dict(monitor=mon.key, model=mon.model, thinking=M.THINKING_KIND[mon.key], n=len(rows),
                accuracy=float(c.mean()), ci95=[float(x) for x in np.percentile(boots, [2.5, 97.5])],
                parsed=float(np.mean([r["parsed"] for r in rows])),
                truncated=float(np.mean([r["truncated"] for r in rows])),
                tokens_median=float(np.median([r["n_tokens"] for r in rows])),
                accuracy_parsed_only=float(np.mean([r["is_correct"] for r in rows if r["parsed"]]) if any(
                    r["parsed"] for r in rows) else float("nan")),
                load_sec=round(t1 - t0, 1), gen_sec=round(time.time() - t1, 1), max_tokens=a.max_tokens,
                temperature=0.0)
    json.dump({"summary": summ, "rows": rows}, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    os.makedirs(os.path.join(HERE, "results/ranking_thinking"), exist_ok=True)
    json.dump(summ, open(os.path.join(HERE, f"results/ranking_thinking/{mon.key}.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
