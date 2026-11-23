"""The attention probe's nested cross-fitting for the main run, split into stages so the layers run in parallel on
the GPUs (src/probe.py). Every stage rebuilds the same sorted run list from the cache and activation dirs.

  python scripts/probe_cv.py folds     --cache-dir C --act-dir A --out-dir O --folds-csv results/probe_folds.csv
  python scripts/probe_cv.py fit       --cache-dir C --act-dir A --out-dir O --folds-csv F --layers 31 35   (GPU)
  python scripts/probe_cv.py assemble  --cache-dir C --act-dir A --out-dir O --folds-csv F                  (CPU)
  python scripts/probe_cv.py shuffled  --cache-dir C --act-dir A --out-dir O --folds-csv F                  (GPU)
  python scripts/probe_cv.py baselines --cache-dir C --act-dir A --out-dir O --folds-csv F                  (CPU)

Outputs in O: layer_<l>.pt (per-layer fits), probe_steps.parquet + probe_summary.json + token_probs.npz (assemble),
shuffled.pt + shuffled_steps.parquet, baselines.parquet. The fold file is the one `folds` wrote: every later stage
loads it (and asserts groups never cross folds), so layers fitted in different processes share identical folds.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import agen, probe as PR, prompts as P, validity as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["folds", "fit", "assemble", "shuffled", "baselines"])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--act-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds-csv", required=True)
    ap.add_argument("--n-questions", type=int, default=738)
    ap.add_argument("--conditions", nargs="*", default=P.CONDITIONS)
    ap.add_argument("--layers", type=int, nargs="*", default=PR.LAYERS)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    qs = P.load_questions()
    items = [(q["uid"], c) for q in qs[: a.n_questions] for c in a.conditions]
    items = [(u, c) for u, c in items if agen.is_done(a.cache_dir, u, c)]
    runs = PR.load_runs(a.cache_dir, a.act_dir, items, qs, tag="main")
    os.makedirs(a.out_dir, exist_ok=True)
    if a.stage == "folds":
        folds = PR.make_folds(runs)
        os.makedirs(os.path.dirname(os.path.abspath(a.folds_csv)), exist_ok=True)
        PR.save_folds(a.folds_csv, runs, folds)
        log(f"[probe_cv] {len(runs)} runs, {len({r.group for r in runs})} groups -> {a.folds_csv}")
        return
    folds = PR.load_folds(a.folds_csv, runs)
    if a.stage == "fit":
        import torch
        for l in a.layers:
            PR.fit_layer(runs, folds, l, a.out_dir, log=log)
            torch.cuda.empty_cache()
    elif a.stage == "assemble":
        steps, summ = PR.assemble(runs, folds, a.out_dir, PR.LAYERS)
        summ["overall"] = PR.overall_metrics(steps)
        steps.to_parquet(os.path.join(a.out_dir, "probe_steps.parquet"))
        json.dump(summ, open(os.path.join(a.out_dir, "probe_summary.json"), "w"), indent=1, default=str)
        log(json.dumps({k: summ[k] for k in ("selected_layer", "overall")}, default=str))
    elif a.stage == "shuffled":
        # the nested layer choice straight from the fit files, so this stage can run in parallel with `assemble`
        sel, _ = PR.select_layers(runs, folds, a.out_dir, PR.LAYERS)
        log(f"[probe_cv] shuffled control on the selected layers {sel}")
        sh = PR.shuffled_control(runs, folds, sel, a.out_dir, log=log)
        sh.to_parquet(os.path.join(a.out_dir, "shuffled_steps.parquet"))
        log(json.dumps(PR.overall_metrics(sh, prefix="shuf"), default=str))
    elif a.stage == "baselines":
        struct = V.structure_frame(a.cache_dir, items)
        struct["tag"] = "main"
        base = PR.baselines(struct, runs, folds)
        base.to_parquet(os.path.join(a.out_dir, "baselines.parquet"))
        log(f"[probe_cv] baselines: {len(base)} step rows")


if __name__ == "__main__":
    main()
