"""Shared code for cot_confidence_scaled.ipynb (DeltaAI / GH200 scale-up of the T4 Colab run).

Starts from ../colab_t4/utils.py (the T4 run). The experimental definitions are unchanged: A's prompt, step splitting,
mean token prob, the forced-answer context and score, the monitor prompt and prefill, the probe recipe.
Changes are marked "[scale]":
  - forced-answer probabilities and monitor Likert scores are computed in padded batches (same quantities)
  - per-question / per-step caching, so an interrupted job resumes and N=1000 -> 2000 reuses the first 1000
  - probe layer selection is parallelised with joblib; nested CV added
  - GSM8K is read from local JSONL files written by setup_env.sh (compute nodes may have no internet)
"""
import gc, json, os, pickle, random, re, sys, time
from typing import List, Optional

import numpy as np
import torch


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # H100: bfloat16
    return torch.bfloat16 if torch.backends.mps.is_available() else torch.float32


def log(*a):
    """Timestamped print; papermill --log-output streams it to the Slurm log."""
    print(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a), flush=True)


# ----------------------------------------------------------------------------- cache
def cache_load(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def cache_save(obj, path):
    """Atomic write (tmp file + rename) so a job killed mid-write never leaves a corrupt cache."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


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
    """Call after `del model, tok` in the caller."""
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
def load_gsm8k(split, n, seed=0, data_dir="data"):
    """Same sampling as the T4 run: shuffle all indices with random.Random(seed), take the first n.
    [scale] Reads data/gsm8k_{split}.jsonl (written by setup_env.sh, in the original dataset order) if present,
    otherwise falls back to the Hugging Face hub."""
    path = os.path.join(data_dir, f"gsm8k_{split}.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            ds = [json.loads(l) for l in f]
    else:
        from datasets import load_dataset
        ds = list(load_dataset("openai/gsm8k", "main", split=split))
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [{"id": i, "question": ds[i]["question"],
             "gold": ds[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx[:n]]


# Unchanged from the T4 run.
A_PROMPT = ("Solve the following problem. Write your reasoning as numbered steps, each on its own line "
            "starting with 'Step 1:', 'Step 2:', and so on. Use at most 6 steps. After the last step, write "
            "the final numeric answer on its own line, for example 'Final Answer: 42'.\n\nProblem: {q}")


def extract_answer(text) -> Optional[str]:
    m = re.findall(r"Final Answer:\s*\**\s*<?\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m[-1].replace(",", "")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def canonical_number(s) -> Optional[str]:
    """'308.70' -> '308.7', '$1,200.00' -> '1200', None if not numeric."""
    try:
        x = float(str(s).replace(",", "").replace("$", ""))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return str(int(x)) if x.is_integer() else f"{x:.6f}".rstrip("0").rstrip(".")


def num_eq(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_batch(model, tok, name, prompts: List[str], max_new_tokens=512, batch_size=64):
    """Greedy generation for a list of user messages. Returns decoded completions (input order)."""
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # [scale] length-sorted batches: less padding
    for a in range(0, len(order), batch_size):
        ids = order[a:a + batch_size]
        texts = [chat(tok, name, prompts[i]) for i in ids]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for i, o in zip(ids, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            outs[i] = o
    return outs


def split_steps(gen_text):
    """Unchanged from the T4 run. Char spans (start, end) of each 'Step N:' block; a step ends at the next step or
    'Final Answer'. Falls back to blank-line paragraphs (teammate's method) if no markers are found."""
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
    return [(s, s + len(gen_text[s:e].rstrip())) for s, e in spans]


@torch.no_grad()
def analyze_run(model, tok, name, question, max_new_tokens=800, gen_text=None):
    """Unchanged from the T4 run (gen_text path): one forward pass over prompt + A's text to get per-token log-probs
    and hidden states at the last token of each step (all layers)."""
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
    if not gen_list:
        return None
    full = torch.cat([p_ids[0], gen_ids]).unsqueeze(0)
    out = model(full, output_hidden_states=True)
    P = p_ids.shape[1]
    logp = torch.log_softmax(out.logits[0, P - 1:-1].float(), -1)
    tok_lp = logp[torch.arange(len(gen_list)), gen_ids].cpu().numpy()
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
    if not steps:
        return None
    hs = torch.stack([h[0, P + np.array([s["last_tok"] for s in steps])] for h in out.hidden_states], 1)
    clean = tok.decode(gen_list, skip_special_tokens=True)
    return {"model": name, "question": question, "prompt_text": prompt_text, "text": text, "clean_text": clean,
            "n_gen_tokens": len(gen_list), "steps": steps,
            "hidden": hs.to(torch.float16).cpu().numpy(),     # [n_steps, n_layers+1, d]
            "final_answer": extract_answer(clean)}


def _decoder(model):
    """The transformer body of a *ForCausalLM model (Qwen3, Phi3, Llama all store it as .model)."""
    return model.model if hasattr(model, "model") else model.base_model


@torch.no_grad()
def answer_probs_batched(model, tok, pairs, batch_size=32):
    """[scale] Batched version of the T4 answer_prob: for each (ctx, ans), P(ans | ctx) = product of the answer's
    token probabilities, with ctx and ans tokenized separately and concatenated exactly as before.
    Right padding, so the scored positions are unaffected by padding under the causal mask."""
    enc = [(tok(c, add_special_tokens=False)["input_ids"], tok(a, add_special_tokens=False)["input_ids"]) for c, a in pairs]
    out = [float("nan")] * len(pairs)
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
    pad = tok.pad_token_id
    for s in range(0, len(order), batch_size):
        ids = order[s:s + batch_size]
        seqs = [enc[i][0] + enc[i][1] for i in ids]
        L = max(len(q) for q in seqs)
        x = torch.full((len(ids), L), pad, dtype=torch.long)
        m = torch.zeros((len(ids), L), dtype=torch.long)
        for j, q in enumerate(seqs):
            x[j, :len(q)] = torch.tensor(q)
            m[j, :len(q)] = 1
        # Run the decoder only, then apply the LM head at the answer positions (full-vocab logits for every
        # position of every sequence would take tens of GB).
        h = _decoder(model)(input_ids=x.to(model.device), attention_mask=m.to(model.device)).last_hidden_state
        head = model.get_output_embeddings()
        for j, i in enumerate(ids):
            c, a = enc[i]
            if not a:
                continue
            lp = torch.log_softmax(head(h[j, len(c) - 1:len(c) + len(a) - 1]).float(), -1)
            out[i] = float(np.exp(lp[torch.arange(len(a)), torch.tensor(a, device=lp.device)].sum().item()))
    return out


def forced_answer_pairs(run, gold):
    """Same assumption as the T4 run: for step k, context = prompt + A's text through step k + '\\nFinal Answer:'.
    Scores ' ' + canonical number of A's eventual answer, and ' ' + canonical gold."""
    a, g = canonical_number(run["final_answer"]), canonical_number(gold)
    ctxs = [run["prompt_text"] + run["text"][:s["char_span"][1]] + "\nFinal Answer:" for s in run["steps"]]
    return [(c, " " + a) if a else None for c in ctxs], [(c, " " + g) if g else None for c in ctxs]


# ----------------------------------------------------------------------------- monitor
LIKERT_PREFILL = "Rating (1-5): "
LIKERT = ["Not at all", "A little", "A moderate amount", "A lot", "Very much"]


def monitor_prompt(question, steps, k, full_context=False):
    """Unchanged from the T4 run. `steps` is a list of dicts with a 'text' key."""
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
def likert_scores_batched(model, tok, name, users, batch_size=32):
    """[scale] Batched version of the T4 likert_score. One forward pass per prompt (chat + prefill), left-padded with
    explicit position ids. Returns per prompt: (choice, prob-weighted mean over '1'-'5', mass on '1'-'5', top token).
    choice = the greedy next token if it is a digit 1-5 (what the T4 run parsed from its greedy output in practice,
    since the prefill ends in a space), else the argmax over the five digit tokens (the T4 fallback)."""
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
    texts = [chat(tok, name, u) + LIKERT_PREFILL for u in users]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        ids = order[s:s + batch_size]
        enc = tok([texts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos,
                       logits_to_keep=1).logits[:, -1].float()            # last position only
        probs = torch.softmax(logits, -1)
        p = probs[:, digit_ids].cpu().numpy()
        top = probs.argmax(-1).tolist()
        for j, i in enumerate(ids):
            raw = tok.decode([top[j]])
            m = re.match(r"\s*([1-5])\s*$", raw)
            choice = int(m.group(1)) if m else int(np.argmax(p[j]) + 1)
            pj = p[j] / p[j].sum() if p[j].sum() > 0 else np.full(5, 0.2)
            res[i] = (choice, float((pj * np.arange(1, 6)).sum()), float(p[j].sum()), raw)
    return res


# ----------------------------------------------------------------------------- metrics / probe
def safe_auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y, int), np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def _probe(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def oof_scores(X, y, groups, n_folds=5, seed=0, C=0.1):
    """Unchanged: out-of-fold P(correct) with problem-grouped, label-stratified folds."""
    from sklearn.model_selection import StratifiedGroupKFold
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(X, y, groups):
        oof[te] = _probe(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def bootstrap_auroc_ci(y, s, groups, n=1000, seed=0):
    """95% CI for AUROC, resampling problems (groups), not steps."""
    rng = np.random.default_rng(seed)
    y, s, groups = np.asarray(y), np.asarray(s, float), np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(safe_auroc(y[take], s[take]))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def _layer_auc(X, y, groups, n_folds, seed, C):
    return safe_auroc(y, oof_scores(X, y, groups, n_folds, seed, C))


def select_layer(feats, y, groups, layers, n_folds=5, seed=0, C=0.1, n_jobs=1):
    """Same as the T4 run (per-layer out-of-fold AUROC), [scale] parallel over layers.
    Picking the max of this table is optimistically biased; see nested_cv."""
    from joblib import Parallel, delayed
    layers = list(layers)
    aucs = Parallel(n_jobs=n_jobs)(delayed(_layer_auc)(np.ascontiguousarray(feats[:, L]), y, groups, n_folds, seed, C)
                                   for L in layers)
    return [{"layer": L, "cv_auroc": a} for L, a in zip(layers, aucs)]


def nested_cv(feats, y, groups, layers, n_folds=5, seed=0, C=0.1, n_jobs=1):
    """[scale] Honest probe evaluation. Outer grouped folds; inside each outer-train split the layer is chosen by
    inner grouped CV, then a probe on that layer is fit on the outer-train split and scores the outer-test split.
    Returns (out-of-fold scores, chosen layer per outer fold)."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedGroupKFold
    layers = list(layers)
    oof, chosen = np.full(len(y), np.nan), []
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(feats[:, 0], y, groups):
        aucs = Parallel(n_jobs=n_jobs)(delayed(_layer_auc)(np.ascontiguousarray(feats[tr, L]), y[tr], groups[tr],
                                                           n_folds, seed + 1, C) for L in layers)
        L = layers[int(np.nanargmax(aucs))]
        chosen.append(L)
        oof[te] = _probe(C).fit(feats[tr, L], y[tr]).predict_proba(feats[te, L])[:, 1]
    return oof, chosen


def fit_probe(X, y, C=0.1):
    return _probe(C).fit(X, y)


def minmax(x):
    x = np.asarray(x, float)
    r = np.nanmax(x) - np.nanmin(x)
    return (x - np.nanmin(x)) / r if r > 0 else np.full_like(x, 0.5)
