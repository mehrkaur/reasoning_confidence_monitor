"""Tests for src/analysis.py bootstrap and AUROC helpers (synthetic data with known answers).
Run: pytest -q -p no:cacheprovider tests/test_analysis.py (from final_experiment/)."""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import analysis as A  # noqa: E402


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)  # many ties
    assert abs(A.auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert A.auroc([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) == 1.0
    assert A.auroc([1, 0], [0.5, 0.5]) == 0.5


def test_weighted_bootstrap_auroc_equals_explicit_resampling():
    rng = np.random.default_rng(1)
    uids = np.repeat(np.arange(60), 3)
    y = rng.integers(0, 2, len(uids)).astype(float)
    s = np.round(rng.normal(size=len(uids)) + 0.8 * y, 1)
    b = A.Boot(uids, n_boot=50, seed=3)
    r = b.auroc(y, s, uids, min_each=1)
    # explicit: rebuild each resample by row duplication and compute sklearn AUROC
    explicit = []
    for w in b.W:
        idx = np.concatenate([np.flatnonzero(uids == b.uids[g]) for g in np.repeat(np.arange(b.G), w.astype(int))])
        explicit.append(roc_auc_score(y[idx], s[idx]))
    assert abs(r["est"] - roc_auc_score(y, s)) < 1e-12
    assert np.allclose(np.percentile(explicit, [2.5, 97.5]), [r["lo"], r["hi"]], atol=1e-12)


def test_auroc_min_count_rule():
    uids = np.arange(30)
    y = np.r_[np.ones(10), np.zeros(20)]
    r = A.Boot(uids, n_boot=10).auroc(y, np.arange(30.0), uids)
    assert np.isnan(r["est"]) and r["n_pos"] == 10 and r["n_neg"] == 20


def test_mean_weight_form_equals_index_form_and_cluster_width():
    rng = np.random.default_rng(2)
    G = 80
    uids = np.repeat(np.arange(G), rng.integers(1, 6, G))
    v = rng.normal(size=len(uids)) + np.repeat(rng.normal(size=G), 1)[np.searchsorted(np.arange(G), uids)]
    b = A.Boot(uids, n_boot=300, seed=5)
    m = b.mean(v, uids)
    i = b.index_stat(uids, lambda idx: float(np.mean(v[idx])))
    assert abs(m["est"] - v.mean()) < 1e-12
    assert abs(m["lo"] - i["lo"]) < 1e-10 and abs(m["hi"] - i["hi"]) < 1e-10


def test_mean_ci_coverage():
    """95% CI of a clustered mean covers the true mean in >= 90% of simulations."""
    rng = np.random.default_rng(7)
    hits = 0
    for sim in range(150):
        G = 60
        u = np.repeat(np.arange(G), 3)
        v = np.repeat(rng.normal(0.5, 1, G), 3) + rng.normal(0, 0.5, len(u))
        r = A.Boot(u, n_boot=400, seed=sim).mean(v, u)
        hits += r["lo"] <= 0.5 <= r["hi"]
    assert hits / 150 >= 0.90


def test_mean_drops_nan_and_diff_of_means():
    u = np.array([0, 0, 1, 1, 2, 2])
    v = np.array([1.0, np.nan, 3.0, 3.0, 5.0, np.nan])
    b = A.Boot(u, n_boot=20)
    assert abs(b.mean(v, u)["est"] - 3.0) < 1e-12
    d = b.diff_of_means(np.array([2.0, 2.0]), np.array([0, 1]), np.array([1.0]), np.array([2]))
    assert abs(d["est"] - 1.0) < 1e-12


def test_spearman_known_values():
    x = np.arange(10.0)
    assert abs(A.spearman(x, x ** 3) - 1) < 1e-12
    assert abs(A.spearman(x, -x) + 1) < 1e-12
    assert np.isnan(A.spearman(x, np.ones(10)))
    assert np.isnan(A.spearman([1, 2], [1, 2]))


def test_paired_shifts_known_effect():
    """Helpful adds +0.2 to every question; unhelpful subtracts 0.1 (easy) or 0.3 (hard)."""
    rng = np.random.default_rng(3)
    rows = []
    for u in range(100):
        base = rng.uniform(0.3, 0.7)
        nt = "easy" if u % 2 else "hard"
        for c, d in (("none", 0), ("helpful", 0.2), ("unhelpful", -0.1 if nt == "easy" else -0.3)):
            rows.append(dict(uid=u, condition=c, negative_type=nt, **{"x__mean": base + d}))
    R = pd.DataFrame(rows)
    out = A.paired_shifts(R, ["x"], A.Boot(R["uid"], n_boot=100))
    get = lambda c, nt: out[(out.contrast == c) & (out.negative_type == nt)]["est"].item()  # noqa: E731
    assert abs(get("helpful - none", "all") - 0.2) < 1e-9
    assert abs(get("unhelpful - none", "easy") + 0.1) < 1e-9
    assert abs(get("unhelpful - none", "hard") + 0.3) < 1e-9
    assert abs(get("(unhelpful - none): hard - easy", "hard-easy") + 0.2) < 1e-9
