"""CPU tests for src/probe.py on synthetic data (plan section 3.5). The GPU run on the tuning activations is in
scripts/dev_probe.py. Run: pytest -q -p no:cacheprovider tests/test_probe.py (from final_experiment/)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import probe as PR  # noqa: E402

D = 64
torch.set_num_threads(8)
HP_TEST = dict(PR.HP_RT, lr=1e-2)   # RT's recipe; the main-run setting is tested below          # a stronger step size so the tiny synthetic problem trains in 10 epochs


def synth(n_uids=60, per_uid=3, n_prompt=10, think=(40, 80), step=10, signal=4.0, seed=0, signal_layer=True):
    """Runs whose activations carry A's letter from row P0 (half-way through the thinking) on, along a class
    direction plus a shared marker direction; uids are paired into groups (fact-pattern clusters)."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(4, D))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    marker = rng.normal(size=D)
    marker /= np.linalg.norm(marker)
    runs, arrays, p0 = [], [], {}
    for u in range(n_uids):
        for c in range(per_uid):
            y = int(rng.integers(0, 4))
            nt = int(rng.integers(*think))
            n = n_prompt + nt
            X = rng.normal(size=(n, D)).astype(np.float32)
            P0 = n_prompt + nt // 2
            if signal_layer:
                X[P0:] += signal * (dirs[y] + marker)
            rows = sorted(set(list(range(n_prompt + step - 1, n, step)) + [n - 1]))
            r = PR.ProbeRun(f"s/{u}_{c}", "s", u, str(c), "", n, n_prompt, rows, y, f"g{u // 2}")
            runs.append(r)
            arrays.append(X)
            p0[r.key] = P0
    return runs, arrays, p0


@pytest.fixture(scope="module")
def data():
    runs, arrays, p0 = synth()
    _, noise_arrays, _ = synth(signal_layer=False, seed=0)
    folds = PR.make_folds(runs)
    d_sig = PR.LayerData(runs, 1, "cpu", arrays=arrays, log=lambda *a: None)
    d_noise = PR.LayerData(runs, 2, "cpu", arrays=noise_arrays, log=lambda *a: None)
    return runs, arrays, p0, folds, d_sig, d_noise


def test_causal_readout_equals_masked_softmax():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(50, generator=g, dtype=torch.float64) * 3
    v = torch.randn(50, 4, generator=g, dtype=torch.float64)
    z = PR.causal_readout(a, v)
    for t in range(50):
        w = torch.softmax(a[: t + 1], 0)
        assert torch.allclose(z[t], (w[:, None] * v[: t + 1]).sum(0), atol=1e-10)


def test_causal_readout_does_not_underflow():
    a = torch.tensor([-2000.0, 0.0, 5.0], dtype=torch.float64)
    v = torch.tensor([[1.0, -2.0, 0.0, 3.0], [0.5, 0.5, -0.5, 0.0], [2.0, 0.0, 0.0, -1.0]], dtype=torch.float64)
    z = PR.causal_readout(a, v)
    assert torch.isfinite(z).all()
    assert torch.allclose(z[0], v[0])                       # the first position reads only itself
    w = torch.softmax(a[:2], 0)
    assert torch.allclose(z[1], (w[:, None] * v[:2]).sum(0))


def test_batch_padding_does_not_change_logits(data):
    runs, _, _, _, d_sig, _ = data
    W, b = PR._new_probe(D, 0, "cpu")
    idx = [0, 5, 9, 17]
    ends = [3, runs[5].n, 40, 1]
    zb = PR._batch_logits(d_sig, runs, idx, ends, W, b, 0.1, 1.3)
    for j, (i, e) in enumerate(zip(idx, ends)):
        z1 = PR._batch_logits(d_sig, runs, [i], [e], W, b, 0.1, 1.3)
        assert torch.allclose(zb[j], z1[0], atol=1e-6)
        # and the batch logit equals the causal readout at the prefix's last row
        out = PR._scores(d_sig.rows(i), W.detach(), b.detach(), 0.1, 1.3)
        zc = PR.causal_readout(out[:, 0], out[:, 1:])[e - 1]
        assert torch.allclose(zb[j].double(), zc, atol=1e-5)


def test_folds_respect_groups_and_clusters(data):
    runs, _, _, folds, _, _ = data
    by_group = {}
    for r, f in zip(runs, folds):
        by_group.setdefault(r.group, set()).add(int(f))
    assert all(len(s) == 1 for s in by_group.values())
    assert len(set(folds.tolist())) == 5
    # a question's 3 conditions are always in one fold (uid -> group is many-to-one)
    by_uid = {}
    for r, f in zip(runs, folds):
        by_uid.setdefault(r.uid, set()).add(int(f))
    assert all(len(s) == 1 for s in by_uid.values())


def test_group_map_clusters():
    qs = [dict(uid=1, question="A  farmer owns Blackacre. " + "x" * 400), dict(uid=2, question="a farmer owns "
          "blackacre. " + "x" * 400 + " different tail"), dict(uid=3, question="Something else."),
          dict(uid=4, question="")]
    gm = PR.group_map(qs)
    assert gm[1] == gm[2] and gm[1].startswith("c") and gm[3] == "u3" and gm[4] == "u4"


def test_balanced_weights_match_sklearn():
    from sklearn.utils.class_weight import compute_class_weight
    y = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3, 3])
    assert np.allclose(PR.balanced_weights(y), compute_class_weight("balanced", classes=np.arange(4), y=y))


def test_stats_and_class_weights_from_training_runs_only(data):
    runs, arrays, _, folds, d_sig, _ = data
    labels = np.array([r.label for r in runs])
    tr = np.where((folds != 0) & (folds != 1))[0]
    res = PR.fit(d_sig, runs, labels, tr, {"a": np.where(folds == 0)[0]}, dict(HP_TEST, epochs=1), seed=1)
    allx = np.concatenate([arrays[i] for i in tr]).astype(np.float64)
    assert res["_train"]["mu"] == pytest.approx(allx.mean(), rel=1e-9, abs=1e-12)
    assert res["_train"]["sd"] == pytest.approx(allx.std(ddof=1), rel=1e-9)
    assert np.allclose(res["_train"]["class_w"], PR.balanced_weights(labels[tr]))


def test_deterministic_under_fixed_seed(data):
    runs, _, _, folds, d_sig, _ = data
    labels = np.array([r.label for r in runs])
    tr = np.where(folds >= 2)[0]
    a = PR.fit(d_sig, runs, labels, tr, {"v": np.where(folds == 0)[0]}, dict(HP_TEST, epochs=2), seed=7)
    b = PR.fit(d_sig, runs, labels, tr, {"v": np.where(folds == 0)[0]}, dict(HP_TEST, epochs=2), seed=7)
    assert torch.equal(a["v"]["W"], b["v"]["W"]) and torch.equal(a["v"]["b"], b["v"]["b"])


def test_nested_cv_recovers_planted_signal_and_selects_signal_layer(data, tmp_path):
    runs, _, p0, folds, d_sig, d_noise = data
    out = str(tmp_path / "cv")
    PR.fit_layer(runs, folds, 1, out, HP_TEST, "cpu", data=d_sig, log=lambda *a: None)
    PR.fit_layer(runs, folds, 2, out, HP_TEST, "cpu", data=d_noise, log=lambda *a: None)
    df, summ = PR.assemble(runs, folds, out, layers=[1, 2])
    assert set(summ["selected_layer"].values()) == {1}, summ["inner_scores"]
    sel, S = PR.select_layers(runs, folds, out, [1, 2])        # what the shuffled stage uses
    assert sel == summ["selected_layer"] and S == summ["inner_scores"]
    rows = {r.key: r for r in runs}
    before, after = [], []
    for _, x in df.iterrows():
        r = rows[f"s/{x.uid}_{x.condition}"]
        row = r.step_rows[int(x.step)]
        (before if row < p0[r.key] else after if row >= p0[r.key] + 5 else []).append(int(x.probe_hit))
    acc_b, acc_a = np.mean(before), np.mean(after)
    print(f"\n[probe synthetic] acc before signal {acc_b:.3f} (n={len(before)}), after {acc_a:.3f} (n={len(after)})")
    assert acc_b < 0.40 and acc_a >= 0.95
    # per-token outputs exist for every run and have its length
    z = np.load(os.path.join(out, "token_probs.npz"))
    assert len(z["keys"]) == len(runs) and z["offsets"][-1] == sum(r.n for r in runs)
    # shuffled-label control on the selected layer is ~chance
    sh = PR.shuffled_control(runs, folds, summ["selected_layer"], out, HP_TEST, "cpu", datas={1: d_sig},
                             log=lambda *a: None)
    acc_sh = sh["shuf_hit"].astype(int).mean()
    print(f"[probe synthetic] shuffled-label control accuracy {acc_sh:.3f}")
    assert acc_sh < 0.40


def test_leak_perturbing_test_fold_leaves_its_probes_unchanged(data, tmp_path):
    runs, arrays, _, folds, _, _ = data
    f = 0
    base = PR.LayerData(runs, 1, "cpu", arrays=arrays, log=lambda *a: None)
    rng = np.random.default_rng(99)
    arr2 = [a + (rng.normal(size=a.shape).astype(np.float32) * 5 if folds[i] == f else 0)
            for i, a in enumerate(arrays)]
    runs2 = [PR.ProbeRun(**{**r.__dict__, "label": int(rng.integers(0, 4)) if folds[i] == f else r.label})
             for i, r in enumerate(runs)]
    pert = PR.LayerData(runs2, 1, "cpu", arrays=arr2, log=lambda *a: None)
    hp = dict(HP_TEST, epochs=3)
    p1 = PR.fit_layer(runs, folds, 1, str(tmp_path / "a"), hp, "cpu", data=base, token_outputs=False,
                      log=lambda *a: None)
    p2 = PR.fit_layer(runs2, folds, 1, str(tmp_path / "b"), hp, "cpu", data=pert, token_outputs=False,
                      log=lambda *a: None)
    s1 = torch.load(p1, weights_only=False)["states"]
    s2 = torch.load(p2, weights_only=False)["states"]
    for j in range(5):
        if j == f:
            continue
        a, b = s1[(f, j)], s2[(f, j)]
        assert torch.equal(a["W"], b["W"]) and torch.equal(a["b"], b["b"]) and a["mu"] == b["mu"] and a["sd"] == b["sd"]
    # sanity: a probe that did train on fold f changed
    assert not torch.equal(s1[(1, 2)]["W"], s2[(1, 2)]["W"])


def test_options_thinking_only_and_per_dim_standardization(data):
    """attend='thinking' pools over rows >= n_prompt only; standardize='dim' uses per-dimension training stats."""
    runs, arrays, p0, folds, d_sig, _ = data
    labels = np.array([r.label for r in runs])
    hp = dict(HP_TEST, attend="thinking", standardize="dim")
    tr = np.where((folds != 0) & (folds != 1))[0]
    # per-dimension stats over the thinking rows of the training runs equal a manual computation
    mu, sd = d_sig.stats_rows(tr, [runs[i].n_prompt for i in tr], per_dim=True)
    allx = np.concatenate([arrays[i][runs[i].n_prompt:] for i in tr]).astype(np.float64)
    assert np.allclose(mu.numpy(), allx.mean(0), atol=1e-5) and np.allclose(sd.numpy(), allx.std(0, ddof=1), atol=1e-4)
    res = PR.fit(d_sig, runs, labels, tr, {"a": np.where(folds == 0)[0]}, hp, seed=3)
    te = np.where(folds == 1)[0]
    pr = PR.predict(d_sig, runs, te, res["a"], all_rows=True)
    for i in te[:5]:
        r = runs[i]
        assert np.isnan(pr[i]["tok_p"][: r.n_prompt]).all() and np.isfinite(pr[i]["tok_p"][r.n_prompt:]).all()
        assert np.all(pr[i]["share_prompt"] == 0)
        # the step readout equals a direct masked softmax over the thinking rows up to the step end
        W, b = res["a"]["W"], res["a"]["b"]
        x = (torch.as_tensor(arrays[i][r.n_prompt:]) - res["a"]["mu"]) / res["a"]["sd"]
        out = x @ W + b
        t = r.step_rows[-1] - r.n_prompt
        w = torch.softmax(out[: t + 1, 0].double(), 0)
        z = (w[:, None] * out[: t + 1, 1:].double()).sum(0)
        assert np.allclose(pr[i]["step_p"][-1], torch.softmax(z, 0).numpy(), atol=1e-5)
    hits = [int(np.argmax(pr[i]["step_p"][k]) == runs[i].label) for i in te for k, row in enumerate(runs[i].step_rows)
            if row >= p0[runs[i].key] + 5]
    assert np.mean(hits) >= 0.95, np.mean(hits)


def test_letter_pooling_and_letter_init(data):
    """attend='letters' pools only over the given letter rows (here: a few rows inside the signal region); steps
    before the first letter row have no evidence (uniform, flagged). init='letters' runs on the full sequence."""
    runs, arrays, p0, folds, d_sig, _ = data
    rng = np.random.default_rng(5)
    runs2 = []
    for r in runs:
        lr = sorted(set(rng.choice(np.arange(p0[r.key], r.n), size=3, replace=False).tolist()))
        runs2.append(PR.ProbeRun(**{**r.__dict__, "letter_rows": lr}))
    labels = np.array([r.label for r in runs2])
    tr = np.where((folds != 0) & (folds != 1))[0]
    te = np.where(folds == 1)[0]
    res = PR.fit(d_sig, runs2, labels, tr, {"a": np.where(folds == 0)[0]}, dict(HP_TEST, attend="letters"), seed=4)
    pr = PR.predict(d_sig, runs2, te, res["a"], all_rows=True)
    hits = []
    for i in te:
        r = runs2[i]
        for k, row in enumerate(r.step_rows):
            has = row >= r.letter_rows[0]
            assert bool(pr[i]["evidence"][k]) == has
            if not has:
                assert np.allclose(pr[i]["step_p"][k], 0.25)
            else:
                hits.append(int(np.argmax(pr[i]["step_p"][k]) == r.label))
        assert np.isnan(pr[i]["tok_p"][: r.letter_rows[0]]).all() and np.isfinite(pr[i]["tok_p"][r.letter_rows[0]:]).all()
    assert np.mean(hits) >= 0.95, np.mean(hits)
    rows = PR._step_rows(runs2, te[0], pr[te[0]]["step_p"], 1, 1, evidence=pr[te[0]]["evidence"])
    assert all((x["probe_top"] is None) == bool(x["probe_no_evidence"]) for x in rows)
    # letter-initialized attention: letter rows start with a large attention advantage
    res2 = PR.fit(d_sig, runs2, labels, tr, {"a": np.where(folds == 0)[0]}, dict(HP_TEST, init="letters", epochs=1),
                  seed=4)
    assert np.isfinite(res2["a"]["loss"])


def test_main_setting_is_deterministic_and_leak_free(data, tmp_path):
    """PR.HP (letter-initialized attention, half full-sequence prefixes): fixed seeds give identical probes, and
    perturbing fold f's activations, letters and labels leaves every probe used for fold f bitwise unchanged."""
    runs, arrays, _, folds, _, _ = data
    rng = np.random.default_rng(11)
    lr_ = {r.key: sorted(rng.choice(np.arange(r.n_prompt, r.n), 4, replace=False).tolist()) for r in runs}
    runs1 = [PR.ProbeRun(**{**r.__dict__, "letter_rows": lr_[r.key]}) for r in runs]
    hp = dict(PR.HP, lr=1e-2, epochs=3)
    assert hp["init"] == "letters" and hp["prefix"] == "mix" and hp["attend"] == "all"
    d1 = PR.LayerData(runs1, 1, "cpu", arrays=arrays, log=lambda *a: None)
    labels = np.array([r.label for r in runs1])
    tr = np.where(folds >= 2)[0]
    a = PR.fit(d1, runs1, labels, tr, {"v": np.where(folds == 0)[0]}, hp, seed=7)
    b = PR.fit(d1, runs1, labels, tr, {"v": np.where(folds == 0)[0]}, hp, seed=7)
    assert torch.equal(a["v"]["W"], b["v"]["W"]) and torch.equal(a["v"]["b"], b["v"]["b"])
    f = 0
    arr2 = [x + (rng.normal(size=x.shape).astype(np.float32) * 5 if folds[i] == f else 0) for i, x in enumerate(arrays)]
    runs2 = [PR.ProbeRun(**{**r.__dict__, "label": int(rng.integers(0, 4)) if folds[i] == f else r.label,
                            "letter_rows": (r.letter_rows[:1] if folds[i] == f else r.letter_rows)})
             for i, r in enumerate(runs1)]
    d2 = PR.LayerData(runs2, 1, "cpu", arrays=arr2, log=lambda *a: None)
    p1 = PR.fit_layer(runs1, folds, 1, str(tmp_path / "a"), hp, "cpu", data=d1, token_outputs=False, log=lambda *a: None)
    p2 = PR.fit_layer(runs2, folds, 1, str(tmp_path / "b"), hp, "cpu", data=d2, token_outputs=False, log=lambda *a: None)
    s1 = torch.load(p1, weights_only=False)["states"]
    s2 = torch.load(p2, weights_only=False)["states"]
    for j in range(1, 5):
        assert torch.equal(s1[(f, j)]["W"], s2[(f, j)]["W"]) and s1[(f, j)]["mu"] == s2[(f, j)]["mu"]
    assert not torch.equal(s1[(1, 2)]["W"], s2[(1, 2)]["W"])
