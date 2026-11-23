"""Step 4 development (B4 diagnosis, GPU): why the RT-default attention probe sits at chance on the tuning
activations, and which minimal change fixes it.

  python scripts/dev_probe_diag.py [--layers 31 47 59]

Single-level grouped CV on the tuning runs (the nested folds of dev_probe.py): for outer fold f, train on the folds
other than f and j = (f + 1) % 5, early-stop on j, predict f. For each variant x layer: out-of-fold accuracy at the
first step, the last step, all steps and by relative position. Writes results/step4_dev/probe_diag.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
from src import probe as PR, prompts as P, validity as V  # noqa: E402
from dev_forced_tuning import items_in  # noqa: E402
from dev_probe import SOURCES  # noqa: E402

VARIANTS = {
    "rt": dict(),                                                   # the plan: RT's code defaults
    "think": dict(attend="thinking"),
    "dim": dict(standardize="dim"),
    "think_dim": dict(attend="thinking", standardize="dim"),
    "think_dim_wd0.1": dict(attend="thinking", standardize="dim", weight_decay=0.1),
    "think_dim_lr3e-4_ep20": dict(attend="thinking", standardize="dim", lr=3e-4, epochs=20),
    # round 2: the training-prefix distribution
    "full_all": dict(prefix="full"),
    "full_think": dict(attend="thinking", prefix="full"),
    "mix_think": dict(attend="thinking", prefix="mix"),
    "late_think": dict(attend="thinking", prefix="late"),
    "mix_all": dict(prefix="mix"),
    # round 3: letting the attention find A's option letters
    "letters": dict(attend="letters"),
    "letters_dim": dict(attend="letters", standardize="dim"),
    "letters_full": dict(attend="letters", prefix="full"),
    "init_letters_all": dict(init="letters"),
    "init_letters_think": dict(attend="thinking", init="letters"),
    # round 4: the remaining combinations, ordered from closest to RT to furthest
    "init_letters_all_mix": dict(init="letters", prefix="mix"),
    "init_letters_all_full": dict(init="letters", prefix="full"),
    "letters_mix": dict(attend="letters", prefix="mix"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*", default=[31, 47, 59])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    import torch
    t0 = time.time()
    qs = P.load_questions()
    runs = []
    for tag, (cdir, adir) in SOURCES.items():
        runs += PR.load_runs(cdir, adir, items_in(cdir), qs, tag=tag)
    runs = sorted(runs, key=lambda r: r.key)
    folds = PR.make_folds(runs)
    labels = np.array([r.label for r in runs])
    out = {}
    for l in a.layers:
        data = PR.LayerData(runs, l, "cuda", log=lambda x: print(x, flush=True))
        for name in a.variants:
            hp = dict(PR.HP_RT, **VARIANTS[name])
            t1 = time.time()
            rows, epochs, vls = [], [], []
            for f in range(5):
                j = (f + 1) % 5
                tr = np.where((folds != f) & (folds != j))[0]
                res = PR.fit(data, runs, labels, tr, {"j": np.where(folds == j)[0]}, hp, seed=1000 * l + f)
                epochs.append(res["j"]["epoch"])
                vls.append(res["j"]["loss"])
                pr = PR.predict(data, runs, np.where(folds == f)[0], res["j"])
                for i, d in pr.items():
                    if labels[i] < 0:
                        continue
                    n = len(d["step_p"])
                    for k, p in enumerate(d["step_p"]):
                        rows.append(dict(uid=runs[i].uid, k=k, n=n, hit=int(np.argmax(p) == labels[i]),
                                         conf=float(p[labels[i]]), share_prompt=float(d["share_prompt"][k])))
            import pandas as pd
            df = pd.DataFrame(rows)
            df["rel_bin"] = V.rel_bin(V.rel_pos(df.k, df.n))
            first, last = df[df.k == 0], df[df.k == df.n - 1]
            mid = df[(df.rel_bin >= 8) & (df.rel_bin <= 11)]
            r = dict(acc_first=float(first.hit.mean()), acc_mid=float(mid.hit.mean()), acc_last=float(last.hit.mean()),
                     acc_all=float(df.hit.mean()), conf_last=float(last.conf.mean()), conf_first=float(first.conf.mean()),
                     best_epochs=epochs, val_loss=float(np.mean(vls)),
                     share_prompt_last=float(last.share_prompt.mean()), sec=round(time.time() - t1, 1))
            out[f"L{l}/{name}"] = r
            print(f"[diag] L{l} {name:24s} first {r['acc_first']:.3f} mid {r['acc_mid']:.3f} last {r['acc_last']:.3f} "
                  f"all {r['acc_all']:.3f} | p(final) last {r['conf_last']:.3f} | val {r['val_loss']:.3f} "
                  f"epochs {epochs} | prompt share {r['share_prompt_last']:.2f} | {r['sec']:.0f}s", flush=True)
        del data
        torch.cuda.empty_cache()
    od = os.path.join(HERE, "results/step4_dev")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "probe_diag.json"), "w"), indent=1)
    print(f"[diag] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
