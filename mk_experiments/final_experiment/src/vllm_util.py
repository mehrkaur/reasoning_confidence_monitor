"""Small vLLM helpers shared by the judge, ranking and forced-answer stages (offline engine, token-id prompts)."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

COMMON = dict(dtype="bfloat16", enable_prefix_caching=True, gpu_memory_utilization=0.90, seed=0)


def make_llm(model: str, tp: int = 1, max_model_len: int = 32768, **kw):
    from vllm import LLM
    args = dict(COMMON, model=model, tensor_parallel_size=tp, max_model_len=max_model_len, max_logprobs=20)
    args.update(kw)
    return LLM(**args)


def score_next(llm, prompts: Sequence[List[int]], target_ids: List[int], use_tqdm=False) -> List[Dict]:
    """Greedy single next token after each prompt, with the exact logprobs of `target_ids` at that position
    (vLLM logprob_token_ids, raw logprobs). Returns per prompt {"lp": [logprob per target], "top": greedy id}."""
    from vllm import SamplingParams, TokensPrompt
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprob_token_ids=list(target_ids))
    outs = llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts], sp, use_tqdm=use_tqdm)
    res = []
    for o in outs:
        c = o.outputs[0]
        d = c.logprobs[0]
        lp = [float(d[t].logprob) if t in d else -math.inf for t in target_ids]
        res.append({"lp": lp, "top": int(c.token_ids[0]) if c.token_ids else None})
    return res
