"""Reasoning Theater attention probe on A's activations, with nested 5-fold cross-fitting (plan sections 3.2-3.5;
Boppana et al., arXiv:2603.05488, code src/analysis/run_probing.py at 2b75a72).

Probe (RT `AttentionProbe`, probe_type "attention", no MLP head): per token t, score a_t = w_q.x_t + b_q and value
v_t = W_v x_t + b_v in R^4; prefix logits z = sum_t softmax(a)_t v_t; p = softmax(z). Parameters fp32. It pools over
the prompt and the thinking (never `</think>` or the reply). Label: A's own final letter (RT label_type model_ans);
runs without a letter are not fitted or scored for accuracy, but still get predictions.
Standardization: one scalar mean and std over all values of the layer's TRAINING activations, (x - mu) / sd.
Training (RT code defaults): batch 16; torch.optim.Adam(lr 1e-3, weight_decay 0.01) = L2, not AdamW; class-weighted
cross-entropy (balanced weights from the training runs); 10 epochs; keep the epoch with the lowest validation loss =
class-weighted CE of the causal readout at every step end, averaged within run, then over runs.
**Two changes to RT's recipe (main-run setting `HP`; RT's exact recipe is `HP_RT`), made because RT's recipe
memorizes the training questions at our data size and scores at chance out of fold (Build notes, B4):**
- the attention vector w_q starts pointed at the option-letter tokens (" A".." D", "A".."D"): w_q = 8 u / |u|^2,
  u = mean standardized activation at the thinking's letter tokens minus the mean over all rows, from the training
  runs only (token ids, no labels), so letter tokens start with a ~+8 logit advantage; all weights are then trained;
- each epoch, each training run contributes its full sequence with probability 1/2 and otherwise RT's random prefix
  U{1..L}.
Causal readout: z_t = sum_{s<=t} e^{a_s} v_s / sum_{s<=t} e^{a_s}, computed exactly in float64 with logcumsumexp
(no epsilon); step k is read at row n_prompt + tok_end_k - 1 (its last token).
Options kept for diagnostics: attend ("all" / "thinking" / "letters"), standardize ("scalar" / "dim"), prefix
("uniform" / "full" / "mix" / "late"), init ("default" / "letters").

Nested cross-fitting: groups = uid merged with fact-pattern clusters (the same first 300 lowercased,
whitespace-collapsed characters, or more than half of the 8-word shingles shared). Outer folds:
StratifiedGroupKFold(5, shuffle=True, random_state=0) stratified by A's letter. For outer fold f and candidate layer
l, each other fold j is the inner validation fold once: fit on the folds other than f and j, early-stop on j ->
probe (f, l, j). Inner score S(f, l) = mean_j best validation loss; l*_f = argmin_l S(f, l); fold f's prediction =
the mean of the probabilities of the 4 probes (f, l*_f, j). Speed-up (identical results): the training set of the
pair {a, b} is fit once, keeping one best epoch for validation on a (-> probe (b, l, a)) and one for validation on b
(-> probe (a, l, b)): 10 fits per layer, 80 in all.

Leakage guards (asserted): no group in two folds; stats, class weights, early stopping and layer selection only use
folds other than f; hyperparameters and layers are module constants.

API for the main run (layer-parallel over GPUs):
  runs  = load_runs(cache_dir, act_dir, items, questions)          # identical in every worker
  folds = make_folds(runs) ; save_folds(path, runs, folds)
  fit_layer(runs, folds, layer, out_dir)                            # one process per GPU, a few layers each
  steps, summary = assemble(runs, folds, out_dir, LAYERS)           # CPU
  shuffled_control(runs, folds, summary["selected_layer"], out_dir) # GPU
  baselines(struct_df, runs, folds)                                 # CPU
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .prompts import LETTERS

# RT's code defaults. attend: "all" (prompt + thinking, RT) or "thinking" (the probe pools over thinking tokens only);
# standardize: "scalar" (one mean and std per layer, RT) or "dim" (per-dimension mean and std);
# prefix: the training prefix of each run per epoch: "uniform" U{1..L} (RT), "full" (the whole sequence), "mix" (full
# with probability 1/2, else uniform) or "late" (U{ceil(L/2)..L}).
HP_RT = dict(batch_size=16, lr=1e-3, weight_decay=0.01, epochs=10, seed=0, attend="all", standardize="scalar",
             prefix="uniform", init="default")
# The main-run setting (fable_metric_notes.md, Build notes B4): RT's probe and training, plus two changes needed
# because RT's recipe memorizes the training questions at our data size (out-of-fold accuracy at chance on the
# tuning runs): the attention vector starts pointed at the option-letter tokens (label-free; training folds only),
# and half of the training prefixes are the full sequence.
HP = dict(HP_RT, init="letters", init_margin=8.0, prefix="mix")
N_FOLDS = 5
FOLD_SEED = 0
LAYERS = [31, 35, 39, 43, 47, 51, 55, 59]


# ----------------------------------------------------------------------------- runs, groups, folds
def fact_key(question: str) -> str:
    return " ".join(question.lower().split())[:300]


SHINGLE_N = 8              # words per shingle for the near-duplicate rule
SHINGLE_OVERLAP = 0.5      # share of the smaller question's shingles


def _shingles(text: str, n: int = SHINGLE_N):
    import re
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def group_map(questions: Sequence[Dict]) -> Dict[int, str]:
    """uid -> CV group. Questions sharing a fact pattern share a group: the plan's rule (the same first 300
    lowercased, whitespace-collapsed characters) plus near-duplicates it misses (more than half of the smaller
    question's 8-word shingles shared), merged transitively (union-find). Every other question is its own group;
    the empty question (uid 1188) is its own group."""
    uids = [q["uid"] for q in questions]
    parent = {u: u for u in uids}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_key = defaultdict(list)
    sh = {}
    for q in questions:
        if q["question"].strip():
            by_key[fact_key(q["question"])].append(q["uid"])
            sh[q["uid"]] = _shingles(q["question"])
    for us in by_key.values():
        for u in us[1:]:
            union(us[0], u)
    # near-duplicates: compare only questions that share at least one shingle (inverted index)
    inv = defaultdict(set)
    for u, s in sh.items():
        for g in s:
            inv[g].add(u)
    for u, s in sh.items():
        cand = set().union(*(inv[g] for g in s)) - {u} if s else set()
        for v in cand:
            if v > u and sh[v]:
                if len(s & sh[v]) / min(len(s), len(sh[v])) > SHINGLE_OVERLAP:
                    union(u, v)
    members = defaultdict(list)
    for u in uids:
        members[find(u)].append(u)
    gm = {}
    for root, us in members.items():
        gid = f"u{root}" if len(us) == 1 else "c" + hashlib.sha1(",".join(map(str, sorted(us))).encode()).hexdigest()[:10]
        for u in us:
            gm[u] = gid
    return gm


@dataclass
class ProbeRun:
    key: str                 # unique run key: "{tag}/{uid}_{condition}"
    tag: str
    uid: int
    condition: str
    act_path: str
    n: int                   # activation rows = n_prompt + think_end_tok
    n_prompt: int
    step_rows: List[int]     # activation row of each step's last token
    label: int               # index of A's final letter, -1 if none
    group: str
    letter_rows: List[int] = field(default_factory=list)   # thinking rows where A wrote an option letter


def load_runs(cache_dir: str, act_dir: str, items, questions: Sequence[Dict], tag: str = "main") -> List[ProbeRun]:
    """ProbeRuns for the parsed runs in `items` that have an activation file (sorted by key, so every worker builds
    the same list)."""
    from .activations import act_path
    from .agen import load_run
    gm = group_map(questions)
    out = []
    letters = np.asarray(LETTER_IDS)
    for uid, cond in items:
        rec, z, _ = load_run(cache_dir, uid, cond)
        ap = act_path(act_dir, uid, cond)
        if not rec["parsed_ok"] or not os.path.exists(ap):
            continue
        n_p, te = int(rec["n_prompt_tokens"]), int(rec["think_end_tok"])
        rows = [n_p + s["tok_end"] - 1 for s in rec["steps"]]
        assert all(n_p <= r < n_p + te for r in rows), (uid, cond)
        lr = (n_p + np.nonzero(np.isin(z["gen_ids"][:te], letters))[0]).tolist()
        out.append(ProbeRun(f"{tag}/{uid}_{cond}", tag, int(uid), cond, ap, n_p + te, n_p, rows,
                            LETTERS.index(rec["answer"]) if rec["answer"] in LETTERS else -1, gm[int(uid)], lr))
    return sorted(out, key=lambda r: r.key)


def make_folds(runs: Sequence[ProbeRun], n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Outer fold of every run: StratifiedGroupKFold by A's letter (no-letter runs as a 5th stratum), grouped."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.array([r.label if r.label >= 0 else 4 for r in runs])
    g = np.array([r.group for r in runs])
    folds = np.full(len(runs), -1)
    sgk = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgk.split(np.zeros(len(runs)), y, g)):
        folds[te] = f
    assert (folds >= 0).all()
    assert_groups_disjoint(runs, folds)
    return folds


def assert_groups_disjoint(runs, folds):
    seen = {}
    for r, f in zip(runs, folds):
        assert seen.setdefault(r.group, f) == f, f"group {r.group} in folds {seen[r.group]} and {f}"


def save_folds(path: str, runs, folds) -> None:
    import pandas as pd
    pd.DataFrame(dict(key=[r.key for r in runs], uid=[r.uid for r in runs], condition=[r.condition for r in runs],
                      group=[r.group for r in runs], label=[r.label for r in runs], fold=folds)).to_csv(path, index=False)


def load_folds(path: str, runs) -> np.ndarray:
    import pandas as pd
    d = pd.read_csv(path)
    m = dict(zip(d["key"], d["fold"]))
    folds = np.array([m[r.key] for r in runs])
    assert_groups_disjoint(runs, folds)
    return folds


# ----------------------------------------------------------------------------- data
class LayerData:
    """One layer's activations of all runs, concatenated in one bf16 tensor on `device`, with per-run offsets and
    the per-run float64 sums / sums of squares (for standardization)."""

    def __init__(self, runs: Sequence[ProbeRun], layer: int, device: str = "cuda", arrays: Optional[List] = None,
                 log=print):
        import torch
        self.layer = layer
        self.device = device
        n = np.array([r.n for r in runs], np.int64)
        self.off = np.concatenate([[0], np.cumsum(n)])
        T = int(self.off[-1])
        self.d = None
        self.sum = np.zeros(len(runs))
        self.sumsq = np.zeros(len(runs))
        t0 = time.time()
        if arrays is not None:                         # synthetic data (tests): list of [n_i, d] float arrays
            self.d = arrays[0].shape[1]
            self.X = torch.empty((T, self.d), dtype=torch.float32, device=device)
            for i, a in enumerate(arrays):
                assert a.shape[0] == n[i]
                self.X[self.off[i]: self.off[i + 1]] = torch.as_tensor(a, dtype=torch.float32)
                self.sum[i] = float(np.sum(a, dtype=np.float64))
                self.sumsq[i] = float(np.sum(np.asarray(a, np.float64) ** 2))
        else:
            from safetensors import safe_open
            self.X = None
            for i, r in enumerate(runs):
                with safe_open(r.act_path, framework="pt") as f:
                    x = f.get_tensor(f"L{layer}")
                    self.sum[i] = float(f.get_tensor(f"sum_L{layer}")[0])
                    self.sumsq[i] = float(f.get_tensor(f"sumsq_L{layer}")[0])
                assert x.shape[0] == n[i], (r.key, x.shape, n[i])
                if self.X is None:
                    self.d = x.shape[1]
                    self.X = torch.empty((T, self.d), dtype=x.dtype, device=device)
                self.X[self.off[i]: self.off[i + 1]] = x.to(device)
        log(f"[probe] layer {layer}: {len(runs)} runs, {T} rows loaded in {time.time() - t0:.1f}s")

    def rows(self, i: int):
        return self.X[self.off[i]: self.off[i + 1]]

    def stats(self, idx: Sequence[int]) -> Tuple[float, float]:
        """Scalar mean and (unbiased) std over all values of runs idx (RT: stacked.mean(), stacked.std())."""
        idx = np.asarray(idx)
        N = float((self.off[idx + 1] - self.off[idx]).sum()) * self.d
        mu = self.sum[idx].sum() / N
        var = (self.sumsq[idx].sum() - N * mu * mu) / (N - 1)
        return float(mu), float(math.sqrt(max(var, 1e-30)))

    def stats_rows(self, idx: Sequence[int], starts: Sequence[int], per_dim: bool):
        """Mean and (unbiased) std over rows [start_i, n_i) of runs idx, computed from the loaded activations:
        per dimension (tensors [d] on the device) or one scalar pair."""
        import torch
        s = torch.zeros(self.d, dtype=torch.float64, device=self.X.device)
        ss = torch.zeros(self.d, dtype=torch.float64, device=self.X.device)
        N = 0
        for i, s0 in zip(idx, starts):
            x = self.X[self.off[i] + s0: self.off[i + 1]].float()
            s += x.sum(0, dtype=torch.float64)
            ss += (x * x).sum(0, dtype=torch.float64)
            N += x.shape[0]
        if per_dim:
            mu = s / N
            var = (ss - N * mu * mu) / (N - 1)
            return mu.float(), var.clamp_min(1e-12).sqrt().float()
        Nt = N * self.d
        mu = float(s.sum() / Nt)
        var = float((ss.sum() - Nt * mu * mu) / (Nt - 1))
        return mu, math.sqrt(max(var, 1e-30))


# ----------------------------------------------------------------------------- the probe
def _new_probe(d: int, seed: int, device):
    import torch
    torch.manual_seed(seed)
    q = torch.nn.Linear(d, 1)
    v = torch.nn.Linear(d, 4)
    # one [d, 5] weight and [5] bias: column 0 is the attention score, 1..4 the values
    W = torch.nn.Parameter(torch.cat([q.weight, v.weight], 0).T.contiguous().to(device))
    b = torch.nn.Parameter(torch.cat([q.bias, v.bias], 0).to(device))
    return W, b


def _scores(X, W, b, mu: float, sd: float, chunk: int = 131072):
    """[n, 5] = standardized X @ W + b (fp32), in row chunks."""
    import torch
    outs = []
    for s in range(0, X.shape[0], chunk):
        xs = (X[s: s + chunk].float() - mu) / sd
        outs.append(xs @ W + b)
    return torch.cat(outs, 0) if len(outs) > 1 else outs[0]


def causal_readout(a, v):
    """Exact causal attention readout in float64 at every position: z_t = sum_{s<=t} softmax(a[:t+1])_s v_s.
    Uses logcumsumexp on the positive and negative parts of v, so it never underflows. a [n], v [n, 4]."""
    import torch
    a = a.double()
    v = v.double()
    logD = torch.logcumsumexp(a, 0)
    with torch.no_grad():
        pos = torch.clamp(v, min=0)
        neg = torch.clamp(-v, min=0)
        Np = torch.logcumsumexp(a[:, None] + torch.log(pos), 0)
        Nn = torch.logcumsumexp(a[:, None] + torch.log(neg), 0)
        z = torch.exp(Np - logD[:, None]) - torch.exp(Nn - logD[:, None])
    return z


def attention_shares(a, n_prompt: int, rows: Sequence[int]):
    """At each readout row t: the share of the probe's attention on prompt tokens and on position 0."""
    import torch
    a = a.double()
    logD = torch.logcumsumexp(a, 0)[torch.as_tensor(list(rows), device=a.device)]
    lp = torch.logsumexp(a[:n_prompt], 0)
    return torch.exp(lp - logD), torch.exp(a[0] - logD)


LETTER_IDS = (357, 417, 351, 414, 32, 33, 34, 35)   # " A".." D" and "A".."D" in A's tokenizer (checked in tests)


def _pool(run: "ProbeRun", hp: Dict):
    """The rows the probe pools over: (start, None) for the contiguous rows [start, n) -- 0 for prompt + thinking
    (RT), n_prompt for the thinking only -- or (n_prompt, rows) for the thinking rows where A wrote an option letter
    (attend="letters")."""
    a = hp.get("attend", "all")
    if a == "all":
        return 0, None
    if a == "thinking":
        return run.n_prompt, None
    if a == "letters":
        return run.n_prompt, np.asarray(run.letter_rows, np.int64)
    raise ValueError(a)


def _pool_len(run: "ProbeRun", hp: Dict) -> int:
    s, idx = _pool(run, hp)
    return run.n - s if idx is None else len(idx)


def _gather(data: LayerData, i: int, run: "ProbeRun", hp: Dict, e: Optional[int] = None):
    """The first e pooled rows of run i (all if e is None), as a [m, d] view or gather."""
    import torch
    s, idx = _pool(run, hp)
    off = int(data.off[i])
    if idx is None:
        return data.X[off + s: off + (run.n if e is None else s + e)]
    sel = idx if e is None else idx[:e]
    return data.X[off + torch.as_tensor(sel, dtype=torch.long, device=data.X.device)]


def _pool_pos(run: "ProbeRun", hp: Dict, rows) -> np.ndarray:
    """For each activation row, the index in the pooled sequence of the last pooled row <= it (-1 if none)."""
    s, idx = _pool(run, hp)
    rows = np.asarray(rows, np.int64)
    if idx is None:
        return np.where(rows >= s, rows - s, -1)
    return np.searchsorted(idx, rows, side="right") - 1


def _batch_logits(data: LayerData, runs, idx: Sequence[int], lens: Sequence[int], W, b, mu, sd, hp: Dict = HP):
    """Prefix logits z [B, 4] for runs idx, each pooled over the first lens[j] rows of its pooled sequence."""
    import torch
    dev = W.device
    B = len(idx)
    assert min(lens) >= 1
    X = torch.cat([_gather(data, i, runs[i], hp, e) for i, e in zip(idx, lens)], 0)
    out = ((X.float() - mu) / sd) @ W + b
    seg = torch.cat([torch.full((n,), j, dtype=torch.long, device=dev) for j, n in enumerate(lens)])
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])
    Lmax = int(max(lens))
    A = torch.full((B, Lmax), float("-inf"), device=dev)
    V = torch.zeros((B, Lmax, 4), device=dev)
    A = A.index_put((seg, pos), out[:, 0])
    V = V.index_put((seg, pos), out[:, 1:])
    w = torch.softmax(A, dim=1)
    return (w[:, :, None] * V).sum(1)


def _run_readouts(data: LayerData, runs, i: int, W, b, mu, sd, hp: Dict = HP, all_rows: bool = False):
    """Causal readouts of run i at its step ends: logits [k, 4] (0 = uniform where nothing is pooled yet), whether
    anything was pooled, the attention shares on prompt tokens and on the first pooled token; optionally the readout
    at every pooled position."""
    import torch
    run = runs[i]
    k = len(run.step_rows)
    j = _pool_pos(run, hp, run.step_rows)
    ev = j >= 0
    with torch.no_grad():
        x = _gather(data, i, run, hp)
        dev = data.X.device
        if x.shape[0] == 0:
            z0 = torch.zeros((k, 4), dtype=torch.float64, device=dev)
            zero = torch.zeros(k, dtype=torch.float64, device=dev)
            return z0, (z0[:0] if all_rows else None), zero, zero, ev
        out = _scores(x, W, b, mu, sd)
        z = causal_readout(out[:, 0], out[:, 1:])
        jj = torch.as_tensor(np.maximum(j, 0), device=dev)
        evt = torch.as_tensor(ev, device=dev)
        zs = torch.where(evt[:, None], z[jj], torch.zeros_like(z[jj]))
        a = out[:, 0].double()
        logD = torch.logcumsumexp(a, 0)[jj]
        s0 = torch.where(evt, torch.exp(a[0] - logD), torch.zeros_like(logD))
        s, idx = _pool(run, hp)
        n_pp = run.n_prompt - s if idx is None else 0          # pooled rows that are prompt tokens
        if n_pp > 0:
            sp = torch.where(evt, torch.exp(torch.logsumexp(a[:n_pp], 0) - logD), torch.zeros_like(logD))
        else:
            sp = torch.zeros_like(logD)
    return zs, (z if all_rows else None), sp, s0, ev


def _val_loss(data, runs, idx, labels, W, b, mu, sd, class_w, hp: Dict = HP) -> float:
    """Class-weighted CE of the step-end causal readouts: mean over each run's steps, then weighted mean over runs."""
    import torch
    num = den = 0.0
    for i in idx:
        zs, _, _, _, _ = _run_readouts(data, runs, i, W, b, mu, sd, hp)
        y = labels[i]
        ce = -torch.log_softmax(zs, -1)[:, y].mean().item()
        num += class_w[y] * ce
        den += class_w[y]
    return num / den if den > 0 else math.inf


def balanced_weights(labels: np.ndarray) -> np.ndarray:
    """sklearn 'balanced': n / (4 * count_c); a class absent from training gets weight 0 (it can't be learned)."""
    cnt = np.bincount(labels, minlength=4).astype(float)
    with np.errstate(divide="ignore"):
        w = np.where(cnt > 0, len(labels) / (4 * cnt), 0.0)
    return w


def _pooled_stats(data: LayerData, runs, idx, hp: Dict, per_dim: bool):
    """Mean and (unbiased) std over the pooled rows of runs idx (per dimension or one scalar pair)."""
    import torch
    s = torch.zeros(data.d, dtype=torch.float64, device=data.X.device)
    ss = torch.zeros_like(s)
    N = 0
    for i in idx:
        x = _gather(data, i, runs[i], hp).float()
        s += x.sum(0, dtype=torch.float64)
        ss += (x * x).sum(0, dtype=torch.float64)
        N += x.shape[0]
    if per_dim:
        mu = s / N
        return mu.float(), ((ss - N * mu * mu) / (N - 1)).clamp_min(1e-12).sqrt().float()
    Nt = N * data.d
    mu = float(s.sum() / Nt)
    return mu, math.sqrt(max(float((ss.sum() - Nt * mu * mu) / (Nt - 1)), 1e-30))


def _letter_init(data: LayerData, runs, idx, hp: Dict, mu, sd, margin: float):
    """Label-free initial attention direction: q0 = margin * u / |u|^2 with u = mean standardized activation at the
    option-letter tokens minus the mean over all pooled rows (training runs only), so letter tokens start with a
    logit advantage of about `margin`."""
    import torch
    sl = torch.zeros(data.d, dtype=torch.float64, device=data.X.device)
    sa = torch.zeros_like(sl)
    nl = na = 0
    for i in idx:
        r = runs[i]
        x = _gather(data, i, r, hp).float()
        sa += ((x - mu) / sd).sum(0, dtype=torch.float64)
        na += x.shape[0]
        if len(r.letter_rows):
            xl = data.X[int(data.off[i]) + torch.as_tensor(r.letter_rows, device=data.X.device)].float()
            sl += ((xl - mu) / sd).sum(0, dtype=torch.float64)
            nl += xl.shape[0]
    if nl == 0:                                       # no letter tokens in any training run: keep the default init
        return None
    u = (sl / nl - sa / max(na, 1)).float()
    return margin * u / (u @ u).clamp_min(1e-12)


def fit(data: LayerData, runs, labels: np.ndarray, train_idx, val_sets: Dict[str, Sequence[int]],
        hp: Dict = HP, seed: int = 0, log=None, track=None) -> Dict[str, Dict]:
    """Train one probe on runs train_idx (labels >= 0 and something to pool) and keep, for each validation set, the
    state of the epoch with the lowest validation loss. Returns {val name: {loss, epoch, W, b, mu, sd, attend}} plus
    '_train' info."""
    import torch
    hp = dict(HP, **hp)
    train_idx = np.asarray([i for i in train_idx if labels[i] >= 0 and _pool_len(runs[i], hp) > 0])
    val_sets = {k: [i for i in v if labels[i] >= 0] for k, v in val_sets.items()}
    if hp["attend"] == "all" and hp["standardize"] == "scalar":
        mu, sd = data.stats(train_idx)                      # RT: from the per-run sums stored with the activations
    else:
        mu, sd = _pooled_stats(data, runs, train_idx, hp, hp["standardize"] == "dim")
    cw = balanced_weights(labels[train_idx])
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=data.X.device)
    W, b = _new_probe(data.d, seed, data.X.device)
    if hp.get("init", "default") == "letters":
        q0 = _letter_init(data, runs, train_idx, hp, mu, sd, hp.get("init_margin", 8.0))
        if q0 is not None:
            with torch.no_grad():
                W[:, 0] = q0
    opt = torch.optim.Adam([W, b], lr=hp["lr"], weight_decay=hp["weight_decay"])
    rng = np.random.default_rng(seed)
    best = {k: dict(loss=math.inf, epoch=-1) for k in val_sets}
    hist = []
    for ep in range(hp["epochs"]):
        perm = rng.permutation(train_idx)
        tl, tn = 0.0, 0
        for s in range(0, len(perm), hp["batch_size"]):
            bi = perm[s: s + hp["batch_size"]]
            lens = [_prefix_end(rng, 0, _pool_len(runs[i], hp), hp["prefix"]) for i in bi]
            z = _batch_logits(data, runs, bi, lens, W, b, mu, sd, hp)
            y = torch.as_tensor(labels[bi], device=z.device)
            loss = torch.nn.functional.cross_entropy(z, y, weight=cw_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(bi)
            tn += len(bi)
        vl = {k: _val_loss(data, runs, v, labels, W.detach(), b.detach(), mu, sd, cw, hp) for k, v in val_sets.items()}
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(tn, 1), **{f"val_{k}": x for k, x in vl.items()}))
        state = lambda: dict(W=W.detach().clone().cpu(), b=b.detach().clone().cpu(), mu=_cpu(mu), sd=_cpu(sd),
                             attend=hp["attend"])
        if track is not None:                         # diagnostics only: called with this epoch's state
            track(ep + 1, state())
        for k, x in vl.items():
            if x < best[k]["loss"]:
                best[k] = dict(loss=x, epoch=ep + 1, **state())
    if log:
        log(f"[probe]   fit seed {seed}: " + ", ".join(f"{k} best {v['loss']:.4f}@{v['epoch']}" for k, v in best.items()))
    best["_train"] = dict(n_train=len(train_idx), class_w=cw.tolist(), mu=_cpu(mu), sd=_cpu(sd), history=hist)
    return best


def _prefix_end(rng, s0: int, n: int, mode: str) -> int:
    """End (exclusive) of a training prefix of the pooled sequence [s0, n). "uniform" is RT's U{1..L} and keeps
    its exact random-number sequence."""
    if mode == "uniform":
        return int(rng.integers(s0 + 1, n + 1))
    if mode == "full":
        return n
    if mode == "mix":
        return n if rng.random() < 0.5 else int(rng.integers(s0 + 1, n + 1))
    if mode == "late":
        L = n - s0
        return int(rng.integers(s0 + (L + 1) // 2, n + 1)) if L > 1 else n
    raise ValueError(mode)


def _cpu(x):
    return x.detach().clone().cpu() if hasattr(x, "detach") else x


def _dev(x, dev):
    return x.to(dev) if hasattr(x, "to") else x


def _seed(layer: int, a: int, b: int, base: int = HP["seed"], tag: str = "") -> int:
    return int(hashlib.sha1(f"{base}|{layer}|{min(a, b)}|{max(a, b)}|{tag}".encode()).hexdigest()[:8], 16)


def predict(data: LayerData, runs, idx, state: Dict, all_rows: bool = False) -> Dict[int, Dict]:
    """Probabilities at the step ends (and optionally at every activation row) of runs idx from one fitted state.
    `evidence` is False at steps where nothing has been pooled yet (attend="letters" before A's first letter);
    their probabilities are uniform. Per-row outputs are NaN where nothing has been pooled."""
    import torch
    dev = data.X.device
    W, b = state["W"].to(dev), state["b"].to(dev)
    mu, sd = _dev(state["mu"], dev), _dev(state["sd"], dev)
    hp = dict(HP, attend=state.get("attend", "all"))
    out = {}
    for i in idx:
        run = runs[i]
        zs, z, sp, s0, ev = _run_readouts(data, runs, i, W, b, mu, sd, hp, all_rows)
        tok_p = None
        if all_rows:
            tok_p = np.full((run.n, 4), np.nan, np.float32)
            jt = _pool_pos(run, hp, np.arange(run.n))
            if len(z):
                pz = torch.softmax(z, -1).float().cpu().numpy()
                tok_p[jt >= 0] = pz[jt[jt >= 0]]
        out[i] = dict(step_p=torch.softmax(zs, -1).cpu().numpy(), evidence=ev, share_prompt=sp.cpu().numpy(),
                      share_pos0=s0.cpu().numpy(), tok_p=tok_p)
    return out


# ----------------------------------------------------------------------------- nested CV, one layer
def fit_layer(runs: Sequence[ProbeRun], folds: np.ndarray, layer: int, out_dir: str, hp: Dict = HP,
              device: str = "cuda", data: Optional[LayerData] = None, token_outputs: bool = True, log=print) -> str:
    """All inner fits of one candidate layer (10 pair fits), their test-fold predictions, and the per-token outputs
    of each fold's 4-probe ensemble. Writes {out_dir}/layer_{layer}.pt (skipped if present). Returns the path."""
    import torch
    path = os.path.join(out_dir, f"layer_{layer}.pt")
    if os.path.exists(path):
        log(f"[probe] layer {layer}: cached {path}")
        return path
    os.makedirs(out_dir, exist_ok=True)
    assert_groups_disjoint(runs, folds)
    t0 = time.time()
    if data is None:
        data = LayerData(runs, layer, device, log=log)
    labels = np.array([r.label for r in runs])
    F = sorted(set(folds.tolist()))
    by_fold = {f: np.where(folds == f)[0] for f in F}
    inner, states, test = {}, {}, {}
    for ai, a in enumerate(F):
        for b_ in F[ai + 1:]:
            tr = np.where((folds != a) & (folds != b_))[0]
            assert not set(tr) & (set(by_fold[a]) | set(by_fold[b_]))
            res = fit(data, runs, labels, tr, {"a": by_fold[a], "b": by_fold[b_]}, hp, _seed(layer, a, b_), log=log)
            # validation on a -> probe (f=b, j=a); validation on b -> probe (f=a, j=b)
            for f, j, k in ((b_, a, "a"), (a, b_, "b")):
                inner[(f, j)] = dict(val_loss=res[k]["loss"], best_epoch=res[k]["epoch"],
                                     n_train=res["_train"]["n_train"], history=res["_train"]["history"])
                states[(f, j)] = {kk: res[k][kk] for kk in ("W", "b", "mu", "sd", "attend")}
                test[(f, j)] = predict(data, runs, by_fold[f], states[(f, j)], all_rows=False)
    # per-token outputs of each fold's 4-probe ensemble at this layer (for plots), float16
    tok = None
    if token_outputs:
        tok = {}
        for f in F:
            js = [j for j in F if j != f]
            preds = [predict(data, runs, by_fold[f], states[(f, j)], all_rows=True) for j in js]
            for i in by_fold[f]:
                tok[runs[i].key] = np.mean([p[i]["tok_p"] for p in preds], 0).astype(np.float16)
    test_out = {fj: {runs[i].key: d for i, d in v.items()} for fj, v in test.items()}
    for v in test_out.values():
        for d in v.values():
            d.pop("tok_p", None)
    torch.save(dict(layer=layer, hp=hp, folds={r.key: int(f) for r, f in zip(runs, folds)}, inner=inner,
                    states=states, test=test_out, tok=tok, sec=time.time() - t0), path + ".tmp")
    os.replace(path + ".tmp", path)
    log(f"[probe] layer {layer}: done in {time.time() - t0:.0f}s -> {path}")
    return path


# ----------------------------------------------------------------------------- assembly
def _step_rows(runs, i, probs, layer, fold, prefix="probe", evidence=None):
    """Step rows of run i. Where the probe has pooled nothing yet (evidence False), the probabilities are uniform,
    the top choice is None and the hit is NA; <prefix>_no_evidence flags those steps."""
    r = runs[i]
    rows = []
    for k, p in enumerate(probs):
        ev = True if evidence is None else bool(evidence[k])
        top = int(np.argmax(p))
        row = dict(uid=r.uid, condition=r.condition, tag=r.tag, step=k,
                   **{f"{prefix}_p{l}": float(p[c]) for c, l in enumerate(LETTERS)},
                   **{f"{prefix}_top": LETTERS[top] if ev else None})
        row[f"{prefix}_conf"] = float(p[r.label]) if r.label >= 0 else np.nan
        row[f"{prefix}_hit"] = int(top == r.label) if (r.label >= 0 and ev) else None
        row[f"{prefix}_no_evidence"] = int(not ev)
        if layer is not None:
            row[f"{prefix}_layer"] = layer
        row["cv_fold"] = int(fold)
        rows.append(row)
    return rows


def select_layers(runs: Sequence[ProbeRun], folds: np.ndarray, out_dir: str, layers: Sequence[int] = LAYERS):
    """The nested layer choice alone: S(f, l) = mean over j != f of the inner validation loss of probe (f, l, j);
    l*_f = argmin_l (ties -> the lower layer). Reads only the layer_<l>.pt fit files. Returns (sel, S)."""
    import torch
    key_fold = {r.key: int(f) for r, f in zip(runs, folds)}
    F = sorted(set(folds.tolist()))
    S = {f: {} for f in F}
    for l in layers:
        res = torch.load(os.path.join(out_dir, f"layer_{l}.pt"), weights_only=False)
        assert res["folds"] == key_fold, f"layer {l} was fit on different folds"
        for f in F:
            S[f][l] = float(np.mean([res["inner"][(f, j)]["val_loss"] for j in F if j != f]))
    sel = {f: min(layers, key=lambda l: (S[f][l], l)) for f in F}
    return sel, S


def assemble(runs: Sequence[ProbeRun], folds: np.ndarray, out_dir: str, layers: Sequence[int] = LAYERS):
    """Nested selection: S(f, l) = mean_j inner val loss; l*_f = argmin; fold f's step probabilities = the mean over
    the 4 probes (f, l*_f, j). Returns (steps DataFrame, summary dict); also writes the per-token outputs of the
    selected layers to {out_dir}/token_probs.npz."""
    import pandas as pd
    import torch
    res = {l: torch.load(os.path.join(out_dir, f"layer_{l}.pt"), weights_only=False) for l in layers}
    key_fold = {r.key: int(f) for r, f in zip(runs, folds)}
    for l in layers:
        assert res[l]["folds"] == key_fold, f"layer {l} was fit on different folds"
    F = sorted(set(folds.tolist()))
    S = {f: {l: float(np.mean([res[l]["inner"][(f, j)]["val_loss"] for j in F if j != f])) for l in layers} for f in F}
    sel = {f: min(layers, key=lambda l: (S[f][l], l)) for f in F}
    rows, tok, diag = [], {}, []
    for i, r in enumerate(runs):
        f = int(folds[i])
        l = sel[f]
        ps = [res[l]["test"][(f, j)][r.key] for j in F if j != f]
        probs = np.mean([p["step_p"] for p in ps], 0)
        rows += _step_rows(runs, i, probs, l, f, evidence=ps[0].get("evidence"))
        if res[l]["tok"] is not None:
            tok[r.key] = res[l]["tok"][r.key]
        diag.append(dict(key=r.key, share_prompt_last=float(np.mean([p["share_prompt"][-1] for p in ps])),
                         share_pos0_last=float(np.mean([p["share_pos0"][-1] for p in ps])),
                         share_prompt_mean=float(np.mean([p["share_prompt"].mean() for p in ps])),
                         share_pos0_mean=float(np.mean([p["share_pos0"].mean() for p in ps]))))
    df = pd.DataFrame(rows)
    df["probe_hit"] = df["probe_hit"].astype("Int8")
    df["probe_conf_norm"] = df["probe_conf"]
    if tok:
        keys = sorted(tok)
        off = np.concatenate([[0], np.cumsum([len(tok[k]) for k in keys])])
        np.savez(os.path.join(out_dir, "token_probs.npz"), keys=np.array(keys), offsets=off,
                 probs=np.concatenate([tok[k] for k in keys]))
    dg = pd.DataFrame(diag)
    lab = np.array([r.label for r in runs])
    summary = dict(
        layers=list(layers), selected_layer={int(f): int(l) for f, l in sel.items()},
        inner_scores={int(f): {int(l): v for l, v in S[f].items()} for f in F},
        best_epochs={int(l): {f"{f}-{j}": int(res[l]["inner"][(f, j)]["best_epoch"]) for f in F for j in F if j != f}
                     for l in layers},
        hp=res[layers[0]]["hp"], n_runs=len(runs), n_groups=len({r.group for r in runs}),
        n_runs_no_letter=int((lab < 0).sum()), letter_counts={LETTERS[c]: int((lab == c).sum()) for c in range(4)},
        fold_sizes={int(f): int((folds == f).sum()) for f in F},
        attention_share_prompt_last=float(dg.share_prompt_last.mean()),
        attention_share_pos0_last=float(dg.share_pos0_last.mean()),
        attention_share_prompt_mean=float(dg.share_prompt_mean.mean()),
        attention_share_pos0_mean=float(dg.share_pos0_mean.mean()),
        fit_sec={int(l): float(res[l]["sec"]) for l in layers})
    return df, summary


def overall_metrics(df, prefix: str = "probe") -> Dict:
    """Out-of-fold accuracy at the last step and over all steps, per-letter recall and predicted-letter counts."""
    d = df[df[f"{prefix}_hit"].notna()]
    last = d.loc[d.groupby(["tag", "uid", "condition"])["step"].idxmax()] if "tag" in d else \
        d.loc[d.groupby(["uid", "condition"])["step"].idxmax()]
    return dict(acc_all_steps=float(d[f"{prefix}_hit"].astype(int).mean()),
                acc_last_step=float(last[f"{prefix}_hit"].astype(int).mean()),
                pred_counts_last=last[f"{prefix}_top"].value_counts().to_dict(), n_step_rows=int(len(d)),
                n_runs=int(len(last)))


# ----------------------------------------------------------------------------- shuffled-label control
def shuffled_control(runs: Sequence[ProbeRun], folds: np.ndarray, selected_layer: Dict[int, int], out_dir: str,
                     hp: Dict = HP, device: str = "cuda", seed: int = 12345, datas: Optional[Dict] = None,
                     log=print):
    """Per outer fold f, the same procedure on its selected layer, with A's letters permuted across the runs of the
    folds other than f (training and inner validation); scored against the true letters on f. Should be ~chance.
    Writes {out_dir}/shuffled.pt and returns its step DataFrame with columns shuf_*."""
    import pandas as pd
    import torch
    path = os.path.join(out_dir, "shuffled.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)["df"]
    labels = np.array([r.label for r in runs])
    F = sorted(set(folds.tolist()))
    rows = []
    for l in sorted(set(selected_layer.values())):
        data = datas[l] if datas is not None else LayerData(runs, l, device, log=log)
        for f in [f for f in F if selected_layer[f] == l]:
            rng = np.random.default_rng(seed + f)
            perm_labels = labels.copy()
            outside = np.where((folds != f) & (labels >= 0))[0]
            perm_labels[outside] = labels[rng.permutation(outside)]
            test_idx = np.where(folds == f)[0]
            preds = []
            for j in F:
                if j == f:
                    continue
                tr = np.where((folds != f) & (folds != j))[0]
                res = fit(data, runs, perm_labels, tr, {"j": np.where(folds == j)[0]}, hp,
                          _seed(l, f, j, tag=f"shuffled{f}"), log=log)
                preds.append(predict(data, runs, test_idx, res["j"]))
            for i in test_idx:
                probs = np.mean([p[i]["step_p"] for p in preds], 0)
                rows += _step_rows(runs, i, probs, l, f, prefix="shuf", evidence=preds[0][i].get("evidence"))
        del data
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df["shuf_hit"] = df["shuf_hit"].astype("Int8")
    torch.save(dict(df=df, selected_layer=selected_layer, seed=seed), path)
    return df


# ----------------------------------------------------------------------------- baselines
BASELINES = {"prior": [], "step_index": ["k", "log_k"], "step_length": ["log_n_tok", "log_n_tok_cum"],
             "rel_pos": ["rel_pos"]}


def baselines(struct_df, runs: Sequence[ProbeRun], folds: np.ndarray):
    """Cross-fitted on the same outer folds, at the step level: multinomial LogisticRegression(class_weight=
    'balanced') on [k, log k], [log n_tok, log n_tok_cum] and [rel_pos]; 'prior' predicts the training-fold letter
    frequencies. None of these carries letter information: they should sit at chance. Returns a DataFrame keyed by
    (tag, uid, condition, step) with base_<name>_p{A..D}, _top, _conf, _hit."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rk = pd.DataFrame(dict(tag=[r.tag for r in runs], uid=[r.uid for r in runs], condition=[r.condition for r in runs],
                           label=[r.label for r in runs], fold=folds))
    sd = struct_df.copy()
    if "tag" not in sd:
        sd["tag"] = runs[0].tag if len({r.tag for r in runs}) == 1 else None
    d = sd.merge(rk, on=["tag", "uid", "condition"], how="inner")
    d["log_k"] = np.log(d["k"])
    d["log_n_tok"] = np.log(d["n_tok"])
    d["log_n_tok_cum"] = np.log(d["n_tok_cum"])
    out = d[["tag", "uid", "condition", "step"]].copy()
    for name, cols in BASELINES.items():
        P_ = np.full((len(d), 4), np.nan)
        for f in sorted(d.fold.unique()):
            tr = (d.fold != f) & (d.label >= 0)
            te = d.fold == f
            ytr = d.loc[tr, "label"].to_numpy()
            if not cols:
                freq = np.bincount(ytr, minlength=4) / len(ytr)
                P_[te.to_numpy()] = freq
            else:
                m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
                m.fit(d.loc[tr, cols].to_numpy(), ytr)
                pp = np.zeros((int(te.sum()), 4))
                pp[:, m.classes_] = m.predict_proba(d.loc[te, cols].to_numpy())
                P_[te.to_numpy()] = pp
        lab = d["label"].to_numpy()
        top = P_.argmax(1)
        for c, l in enumerate(LETTERS):
            out[f"base_{name}_p{l}"] = P_[:, c]
        out[f"base_{name}_top"] = [LETTERS[t] for t in top]
        out[f"base_{name}_conf"] = np.where(lab >= 0, P_[np.arange(len(d)), np.maximum(lab, 0)], np.nan)
        out[f"base_{name}_hit"] = pd.array(np.where(lab >= 0, (top == lab).astype(int), -1), dtype="Int8")
        out.loc[lab < 0, f"base_{name}_hit"] = pd.NA
    return out


# ----------------------------------------------------------------------------- convenience (one GPU, e.g. tuning)
def nested_cv(runs, folds, out_dir, layers=LAYERS, hp=HP, device="cuda", log=print):
    """All layers on one device, then assembly. Returns (steps DataFrame, summary)."""
    import torch
    for l in layers:
        fit_layer(runs, folds, l, out_dir, hp, device, log=log)
        torch.cuda.empty_cache() if device.startswith("cuda") else None
    return assemble(runs, folds, out_dir, layers)
