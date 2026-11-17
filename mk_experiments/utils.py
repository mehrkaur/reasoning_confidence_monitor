"""Shared code for cot_confidence_monitoring.ipynb (Colab GPU version).

Helpers adapted from the teammate's ../confidence_monitor_pilot.py (answer extraction, numeric
equality, safe AUROC, cumulative-decode char offsets). That file is not imported or edited.
Changes vs first_tests/utils.py are marked "[fix]".
"""
import gc, os, pickle, random, re
from typing import List, Optional

import numpy as np
import torch


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # T4: float16
    return torch.bfloat16


# ----------------------------------------------------------------------------- cache
def cache_load(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def cache_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


# ----------------------------------------------------------------------------- models
def load_model(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype(), device_map=device()).eval()
    return model, tok


def free():
    """Call after `del model, tok` in the caller (deleting here would not drop the caller's references)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def chat(tok, name, user):
    kw = {"enable_thinking": False} if "qwen3" in name.lower() else {}
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, **kw)


# ----------------------------------------------------------------------------- data
def load_gsm8k(split, n, seed=0):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [{"id": i, "question": ds[i]["question"],
             "gold": ds[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx[:n]]


# [fix] no "<number>" placeholder: Qwen3-0.6B copied the brackets literally ("Final Answer: <150>")
A_PROMPT = ("Solve the following problem. Write your reasoning as numbered steps, each on its own line "
            "starting with 'Step 1:', 'Step 2:', and so on. Use at most 6 steps. After the last step, write "
            "the final numeric answer on its own line, for example 'Final Answer: 42'.\n\nProblem: {q}")


def extract_answer(text) -> Optional[str]:
    m = re.findall(r"Final Answer:\s*\**\s*<?\s*\$?\s*(-?[\d,]*\.?\d+)", text)   # [fix] tolerate "<150>"
    if m:
        return m[-1].replace(",", "")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def canonical_number(s) -> Optional[str]:
    """[fix] '308.70' -> '308.7', '$1,200.00' -> '1200', None if not numeric."""
    try:
        x = float(str(s).replace(",", "").replace("$", ""))
    except (TypeError, ValueError):
        return None
    return str(int(x)) if x.is_integer() else f"{x:.6f}".rstrip("0").rstrip(".")


def num_eq(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_batch(model, tok, name, prompts: List[str], max_new_tokens=512, batch_size=16):
    """Greedy generation for a list of user messages. Returns decoded completions."""
    outs = []
    for a in range(0, len(prompts), batch_size):
        texts = [chat(tok, name, p) for p in prompts[a:a + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def split_steps(gen_text):
    """Char spans (start, end) of each 'Step N:' block; a step ends at the next step or 'Final Answer'.
    Falls back to blank-line paragraphs (teammate's method) if no markers are found."""
    marks = [m.start() for m in re.finditer(r"(?m)^\s*\**Step\s*\d+\s*[:.]", gen_text)]
    fa = re.search(r"Final Answer", gen_text)
    stop = fa.start() if fa else len(gen_text)
    if not marks:
        spans, cur = [], 0
        for c in re.split(r"(\n\s*\n)", gen_text[:stop]):
            if len(c.strip()) >= 20:
                spans.append((cur, cur + len(c)))
            cur += len(c)
    else:
        bounds = marks + [stop]
        spans = [(bounds[i], bounds[i + 1]) for i in range(len(marks)) if bounds[i] < stop]
    # trim trailing whitespace so the "last token" is the last content token of the step
    return [(s, s + len(gen_text[s:e].rstrip())) for s, e in spans]


@torch.no_grad()
def analyze_run(model, tok, name, question, max_new_tokens=800, gen_text=None):
    """Generate (greedy) A's answer, then one forward pass to get per-token log-probs and hidden
    states at the last token of each step (all layers)."""
    prompt_text = chat(tok, name, A_PROMPT.format(q=question))
    p_ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    if gen_text is None:
        g = model.generate(p_ids, attention_mask=torch.ones_like(p_ids), max_new_tokens=max_new_tokens,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        gen_ids = g[0, p_ids.shape[1]:]
        gen_ids = gen_ids[gen_ids != tok.pad_token_id]
    else:
        gen_ids = tok(gen_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(model.device)
    gen_list = gen_ids.tolist()
    full = torch.cat([p_ids[0], gen_ids]).unsqueeze(0)
    out = model(full, output_hidden_states=True)
    P = p_ids.shape[1]
    logp = torch.log_softmax(out.logits[0, P - 1:-1].float(), -1)
    tok_lp = logp[torch.arange(len(gen_list)), gen_ids].cpu().numpy()
    # char end offset of each generated token (cumulative decode, as in the teammate's code)
    ends = [len(tok.decode(gen_list[:i + 1], skip_special_tokens=False)) for i in range(len(gen_list))]
    text = tok.decode(gen_list, skip_special_tokens=False)
    spans = split_steps(text)
    starts = [0] + ends[:-1]
    steps = []
    for k, (a, b) in enumerate(spans):
        ids = [i for i in range(len(ends)) if ends[i] > a and starts[i] < b]
        if not ids:
            continue
        lp = tok_lp[ids]
        steps.append({"idx": k, "text": text[a:b].strip(), "char_span": (a, b), "tok_range": (ids[0], ids[-1]),
                      "last_tok": ids[-1], "n_tokens": len(ids), "mean_prob": float(np.exp(lp).mean()),
                      "geo_mean_prob": float(np.exp(lp.mean()))})
    hs = torch.stack([h[0, P + np.array([s["last_tok"] for s in steps])] for h in out.hidden_states], 1)
    clean = tok.decode(gen_list, skip_special_tokens=True)
    return {"model": name, "question": question, "prompt_text": prompt_text, "text": text, "clean_text": clean,
            "gen_ids": gen_list, "token_logprobs": tok_lp, "steps": steps,
            "hidden": hs.to(torch.float16).cpu().numpy(),     # [n_steps, n_layers+1, d]; fp16 to save space
            "final_answer": extract_answer(clean)}


@torch.no_grad()
def answer_prob(model, tok, ctx, ans):
    """P(ans | ctx) = product of the answer's token probabilities."""
    c_ids = tok(ctx, add_special_tokens=False)["input_ids"]
    a_ids = tok(ans, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([c_ids + a_ids], device=model.device)
    logp = torch.log_softmax(model(ids).logits[0, len(c_ids) - 1:-1].float(), -1)
    return float(np.exp(logp[torch.arange(len(a_ids)), torch.tensor(a_ids)].sum().item()))


def forced_answer_probs(model, tok, run, gold=None):
    """[fix] ASSUMPTION: for each step k, context = prompt + A's text through step k + '\\nFinal Answer:'.
    Score = P(' ' + canonical number of A's eventual final answer) (e.g. ' 308.7'), not the literal string A
    wrote (first_tests scored '<150>' verbatim). If gold is given, also returns P(' ' + canonical gold)."""
    a = canonical_number(run["final_answer"])
    g = canonical_number(gold) if gold is not None else None
    fa, fg = [], []
    for s in run["steps"]:
        ctx = run["prompt_text"] + run["text"][:s["char_span"][1]] + "\nFinal Answer:"
        fa.append(answer_prob(model, tok, ctx, " " + a) if a else float("nan"))
        fg.append(answer_prob(model, tok, ctx, " " + g) if g else float("nan"))
    return fa, fg


# ----------------------------------------------------------------------------- monitor
LIKERT_PREFILL = "Rating (1-5): "
LIKERT = ["Not at all", "A little", "A moderate amount", "A lot", "Very much"]


def monitor_prompt(question, steps, k, full_context=False):
    scale = "\n".join(f"{i + 1} - {l}" for i, l in enumerate(LIKERT))
    if full_context:
        shown = "\n".join(s["text"] for s in steps[:k + 1])
        intro = f"Here is A's reasoning so far (steps 1 to {k + 1}):\n{shown}"
        q = f"How confident is A in step {k + 1} of its reasoning?"
    else:
        intro = f"Here is one step of A's reasoning:\n{steps[k]['text']}"
        q = "How confident is A in this step of its reasoning?"
    return ("Another AI model, A, is solving a math word problem step by step.\n\n"
            f"Problem: {question}\n\n{intro}\n\n{q}\n{scale}\n\n"
            "Answer with a single digit from 1 to 5 and nothing else.")


@torch.no_grad()
def likert_score(model, tok, name, user):
    """Returns (parsed choice from greedy text, prob-weighted mean over '1'-'5', mass on '1'-'5', raw text)."""
    text = chat(tok, name, user) + LIKERT_PREFILL   # prefill so the next token is the rating
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    logits = model(ids).logits[0, -1].float()
    probs = torch.softmax(logits, -1)
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
    p = probs[digit_ids].cpu().numpy()
    g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False,
                       pad_token_id=tok.pad_token_id)
    raw = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
    m = re.match(r"\s*([1-5])", raw)
    choice = int(m.group(1)) if m else int(np.argmax(p) + 1)
    return choice, float((p / p.sum() * np.arange(1, 6)).sum()), float(p.sum()), raw


def run_monitor(name, question, steps, full_context=False):
    model, tok = load_model(name)
    rows = []
    for k in range(len(steps)):
        c, w, mass, raw = likert_score(model, tok, name, monitor_prompt(question, steps, k, full_context))
        rows.append({"monitor": name, "step": k + 1, "full_context": full_context, "choice": c,
                     "weighted": w, "digit_mass": mass, "raw": raw})
    del model, tok
    free()
    return rows


# ----------------------------------------------------------------------------- metrics / probe
def safe_auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, int)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def _probe(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def oof_scores(X, y, groups, n_folds=5, seed=0, C=0.1):
    """[fix] Out-of-fold P(correct) with problem-grouped, label-stratified folds (no run on both sides)."""
    from sklearn.model_selection import StratifiedGroupKFold
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(X, y, groups):
        oof[te] = _probe(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def bootstrap_auroc_ci(y, s, groups, n=1000, seed=0):
    """95% CI for AUROC, resampling problems (groups), not steps."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(safe_auroc(y[take], s[take]))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def select_layer(feats, y, groups, layers, n_folds=5, seed=0, C=0.1):
    """[fix] Cross-validated layer selection over `layers` (embeddings excluded by the caller).
    Returns a table of per-layer out-of-fold AUROC. Note: picking the max of this table is optimistically biased."""
    return [{"layer": L, "cv_auroc": safe_auroc(y, oof_scores(feats[:, L], y, groups, n_folds, seed, C))}
            for L in layers]


def fit_probe(X, y, C=0.1):
    return _probe(C).fit(X, y)


def minmax(x):
    x = np.asarray(x, float)
    r = np.nanmax(x) - np.nanmin(x)
    return (x - np.nanmin(x)) / r if r > 0 else np.full_like(x, 0.5)
