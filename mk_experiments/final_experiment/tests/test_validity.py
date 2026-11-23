"""Tests for src/validity.py (plan section 5): RT's relative-position bins, exact recovery of known per-bin rates,
and bootstrap-CI coverage. Run: pytest -q -p no:cacheprovider tests/test_validity.py (from final_experiment/)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import validity as V  # noqa: E402


def test_rel_pos_and_bins_follow_rt():
    assert V.rel_pos([0], [1]).tolist() == [0.5] and V.rel_bin([0.5]).tolist() == [10]
    assert V.rel_bin(V.rel_pos([0, 1], [2, 2])).tolist() == [0, 19]
    assert V.rel_bin(V.rel_pos(np.arange(6), np.full(6, 6))).tolist() == [0, 4, 8, 12, 16, 19]
    # RT: (step - min) / (max - min), then int(rel * 20) clipped to [0, 19]
    for n in range(2, 60):
        k = np.arange(n)
        rt = np.clip(((k - 0) / (n - 1) * 20).astype(int), 0, 19)
        assert V.rel_bin(V.rel_pos(k, np.full(n, n))).tolist() == rt.tolist()


def test_structure_rows():
    rec = dict(parsed_ok=True, steps=[dict(tok_start=0, tok_end=10), dict(tok_start=10, tok_end=25),
                                      dict(tok_start=25, tok_end=30)])
    rows = V.structure_rows(rec)
    assert [r["k"] for r in rows] == [1, 2, 3] and [r["n_tok_cum"] for r in rows] == [10, 25, 30]
    assert [r["rel_bin"] for r in rows] == [0, 10, 19]
    assert V.structure_rows(dict(parsed_ok=False, steps=[])) == []


def test_known_rates_recovered_exactly():
    rows = []
    k = {b: (b * 7) % 21 for b in range(20)}             # hits per 20 rows in bin b: rate k_b / 20
    k = {b: min(v, 20) for b, v in k.items()}
    for g in range(50):
        for b in range(20):
            for i in range(20):
                rows.append(dict(uid=g, rel_bin=b, hit=int(i < k[b])))
    df = pd.DataFrame(rows)
    t = V.bin_accuracy(df, "hit", n_boot=200)
    assert np.allclose(t.acc.to_numpy(), [k[b] / 20 for b in range(20)], atol=0, rtol=0)
    assert (t.n == 1000).all() and (t.n_groups == 50).all()
    # every group identical -> the bootstrap can't move the estimate
    assert np.allclose(t.lo, t.acc) and np.allclose(t.hi, t.acc)


def test_nullable_hits_and_empty_bins():
    df = pd.DataFrame(dict(uid=[1, 1, 2, 2], rel_bin=[0, 19, 0, 19], hit=pd.array([1, pd.NA, 0, 1], dtype="Int8")))
    t = V.bin_accuracy(df, "hit", n_boot=100)
    assert t.loc[0, "acc"] == 0.5 and t.loc[19, "acc"] == 1.0 and t.loc[19, "n"] == 1
    assert np.isnan(t.loc[5, "acc"]) and t.loc[5, "n"] == 0


def test_bootstrap_ci_coverage():
    rng = np.random.default_rng(0)
    p = np.linspace(0.2, 0.95, 20)
    cover = np.zeros(20)
    n_sim = 200
    for s in range(n_sim):
        uids, bins, hits = [], [], []
        for g in range(80):
            for b in range(20):
                m = int(rng.integers(1, 4))
                uids += [g] * m
                bins += [b] * m
                hits += list((rng.random(m) < p[b]).astype(int))
        t = V.bin_accuracy(pd.DataFrame(dict(uid=uids, rel_bin=bins, hit=hits)), "hit", n_boot=400, seed=s)
        cover += ((t.lo.to_numpy() <= p) & (p <= t.hi.to_numpy()))
    cov = cover / n_sim
    print(f"\n[validity] CI coverage per bin: min {cov.min():.3f}, mean {cov.mean():.3f}")
    assert cov.mean() >= 0.90 and cov.min() >= 0.85


def test_accuracy_table_by_condition():
    df = pd.DataFrame(dict(uid=[1, 1, 2, 2], condition=["none", "helpful", "none", "helpful"], rel_bin=[0, 0, 0, 0],
                           a=[1, 0, 1, 1], b=[0, 0, 0, 1]))
    t = V.accuracy_table(df, {"A": "a", "B": "b"}, by="condition", n_boot=50)
    x = t[(t.method == "A") & (t.condition == "none") & (t.bin == 0)]
    assert x.acc.iloc[0] == 1.0 and x.n.iloc[0] == 2
