"""Step 4 development (B4 diagnosis, GPU): out-of-fold accuracy of the attention probe after every epoch (not only
the early-stopped one), to see whether the validation-loss selection hides a probe that does read the final answer.

  python scripts/dev_probe_epochs.py [--layers 31 47] [--variants rt full_think]
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
from src import probe as PR, prompts as P, validity as V  # noqa: E402
from dev_forced_tuning import items_in  # noqa: E402
from dev_probe import SOURCES  # noqa: E402
from dev_probe_diag import VARIANTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*", default=[31, 47])
    ap.add_argument("--variants", nargs="*", default=["rt", "think", "full_think", "mix_all"])
    ap.add_argument("--epochs", type=int, default=20)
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
            hp = dict(PR.HP_RT, **VARIANTS[name], epochs=a.epochs)
            per_ep = {}
            for f in range(5):
                j = (f + 1) % 5
                tr = np.where((folds != f) & (folds != j))[0]
                te = [i for i in np.where(folds == f)[0] if labels[i] >= 0]

                def track(ep, state, te=te):
                    pr = PR.predict(data, runs, te, state)
                    last = [int(np.argmax(pr[i]["step_p"][-1]) == labels[i]) for i in te]
                    first = [int(np.argmax(pr[i]["step_p"][0]) == labels[i]) for i in te]
                    allh = [int(np.argmax(p) == labels[i]) for i in te for p in pr[i]["step_p"]]
                    d = per_ep.setdefault(ep, dict(last=[], first=[], all=[]))
                    d["last"] += last; d["first"] += first; d["all"] += allh

                res = PR.fit(data, runs, labels, tr, {"j": np.where(folds == j)[0]}, hp, seed=1000 * l + f, track=track)
                for h in res["_train"]["history"]:
                    per_ep[h["epoch"]].setdefault("train_loss", []).append(h["train_loss"])
                    per_ep[h["epoch"]].setdefault("val_loss", []).append(h["val_j"])
            rows = {ep: dict(acc_last=float(np.mean(d["last"])), acc_first=float(np.mean(d["first"])),
                             acc_all=float(np.mean(d["all"])), train_loss=float(np.mean(d["train_loss"])),
                             val_loss=float(np.mean(d["val_loss"]))) for ep, d in sorted(per_ep.items())}
            out[f"L{l}/{name}"] = rows
            line = " ".join(f"{ep}:{r['acc_last']:.2f}/{r['train_loss']:.2f}/{r['val_loss']:.2f}" for ep, r in rows.items()
                            if ep in (1, 2, 3, 5, 8, 10, 15, 20))
            print(f"[epochs] L{l} {name:12s} epoch:acc_last/train_loss/val_loss  {line}", flush=True)
        del data
        torch.cuda.empty_cache()
    od = os.path.join(HERE, "results/step4_dev")
    json.dump(out, open(os.path.join(od, "probe_epochs.json"), "w"), indent=1)
    print(f"[epochs] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
