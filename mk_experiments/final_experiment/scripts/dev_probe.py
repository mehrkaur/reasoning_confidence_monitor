"""Step 4 development (B4 + B5, GPU): the attention probe's nested 5-fold cross-fitting on the tuning activations
(v9fp + v9 traces, 375 runs, 95 questions), the shuffled-label control, the four baselines and the validity bins
(probe, forced answers, baselines, shuffled) with bootstrap CIs over questions.

  python scripts/dev_probe.py

Pass criteria (plan section 3.5): accuracy in the last bin >= 0.9 and rising with position; shuffled control
<= 0.35. Writes results/step4_dev/probe_*.{json,csv} and the fold file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
from src import probe as PR, prompts as P, validity as V  # noqa: E402
from dev_forced_tuning import items_in  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")
SOURCES = {  # tag -> (cache dir, activation dir)
    "v9fp": (f"{ROOT}/cache/tuning/v9fp_medium_16384", f"{ROOT}/activations/tuning/v9fp_medium_16384"),
    "v9": (f"{ROOT}/cache/tuning/v9_medium_16384", f"{ROOT}/activations/tuning/v9_medium_16384"),
}
FORCED = {"v9fp": f"{ROOT}/cache/tuning_forced/v9fp_medium_16384", "v9": f"{ROOT}/cache/tuning_forced/v9_medium_16384"}
OUT = f"{ROOT}/cache/tuning_probe"


def main():
    import torch
    from transformers import AutoTokenizer
    from src import forced
    from dev_probe_diag import VARIANTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="rt", help="probe setting from dev_probe_diag.VARIANTS (rt = the plan)")
    a = ap.parse_args()
    hp = dict(PR.HP_RT, **VARIANTS[a.variant])
    out_dir = OUT if a.variant == "rt" else f"{OUT}_{a.variant}"
    sfx = "" if a.variant == "rt" else f"_{a.variant}"
    print(f"[dev_probe] variant {a.variant}: {json.dumps(hp)} -> {out_dir}", flush=True)
    t0 = time.time()
    qs = P.load_questions()
    runs, structs, fas = [], [], []
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")
    for tag, (cdir, adir) in SOURCES.items():
        items = items_in(cdir)
        runs += PR.load_runs(cdir, adir, items, qs, tag=tag)
        s = V.structure_frame(cdir, items)
        s["tag"] = tag
        structs.append(s)
        if os.path.isdir(FORCED[tag]):
            f = forced.steps_frame(tok, cdir, items, FORCED[tag])
            f["tag"] = tag
            fas.append(f)
    runs = sorted(runs, key=lambda r: r.key)
    struct = pd.concat(structs, ignore_index=True)
    folds = PR.make_folds(runs)
    od = os.path.join(HERE, "results/step4_dev")
    os.makedirs(od, exist_ok=True)
    PR.save_folds(os.path.join(od, f"probe_folds_tuning{sfx}.csv"), runs, folds)
    print(f"[dev_probe] {len(runs)} runs, {len({r.group for r in runs})} groups, fold sizes "
          f"{np.bincount(folds).tolist()}", flush=True)
    steps, summ = PR.nested_cv(runs, folds, out_dir, PR.LAYERS, hp=hp, log=lambda x: print(x, flush=True))
    summ["variant"], summ["hp_used"] = a.variant, hp
    summ["overall"] = PR.overall_metrics(steps)
    print(json.dumps(summ["selected_layer"]), json.dumps(summ["overall"]), flush=True)
    sh = PR.shuffled_control(runs, folds, summ["selected_layer"], out_dir, hp=hp, log=lambda x: print(x, flush=True))
    summ["shuffled_overall"] = PR.overall_metrics(sh, prefix="shuf")
    base = PR.baselines(struct, runs, folds)
    keys = ["tag", "uid", "condition", "step"]
    df = struct.merge(steps, on=keys, how="left").merge(sh, on=keys, how="left", suffixes=("", "_shuf"))
    df = df.merge(base, on=keys, how="left")
    if fas:
        df = df.merge(pd.concat(fas, ignore_index=True), on=keys, how="left")
    df.to_parquet(os.path.join(out_dir, "probe_steps_tuning.parquet"))
    methods = {"probe": "probe_hit", "forced": "fa_hit", "shuffled": "shuf_hit",
               **{f"base_{b}": f"base_{b}_hit" for b in PR.BASELINES}}
    tab = V.accuracy_table(df, methods, n_boot=2000)
    tab.to_csv(os.path.join(od, f"validity_bins_tuning{sfx}.csv"), index=False)
    tabc = V.accuracy_table(df, {"probe": "probe_hit", "forced": "fa_hit"}, by="condition", n_boot=2000)
    tabc.to_csv(os.path.join(od, f"validity_bins_tuning_by_condition{sfx}.csv"), index=False)
    piv = tab.pivot(index="bin", columns="method", values="acc").round(3)
    nn = tab[tab.method == "probe"].set_index("bin")["n"]
    piv.insert(0, "n", nn)
    print(piv.to_string(), flush=True)
    pr = tab[tab.method == "probe"].set_index("bin")
    summ["validity"] = dict(probe_last_bin=float(pr.loc[19, "acc"]), probe_first_bin=float(pr.loc[0, "acc"]),
                            probe_last_bin_ci=[float(pr.loc[19, "lo"]), float(pr.loc[19, "hi"])],
                            shuffled_all=float(df.shuf_hit.dropna().astype(int).mean()),
                            forced_last_bin=float(tab[(tab.method == "forced") & (tab.bin == 19)].acc.iloc[0])
                            if fas else None,
                            baselines_all={b: float(df[f"base_{b}_hit"].dropna().astype(int).mean())
                                           for b in PR.BASELINES})
    summ["pass"] = dict(last_bin_ge_0_9=summ["validity"]["probe_last_bin"] >= 0.9,
                        rising=summ["validity"]["probe_last_bin"] > summ["validity"]["probe_first_bin"],
                        shuffled_le_0_35=summ["validity"]["shuffled_all"] <= 0.35)
    summ["sec_total"] = round(time.time() - t0, 1)
    json.dump(summ, open(os.path.join(od, f"probe_summary_tuning{sfx}.json"), "w"), indent=1, default=str)
    print(json.dumps({k: summ[k] for k in ("selected_layer", "overall", "shuffled_overall", "validity", "pass",
                                           "attention_share_prompt_last", "attention_share_pos0_last",
                                           "sec_total")}, indent=1, default=str), flush=True)
    print("[dev_probe] inner scores (fold -> layer -> loss):", json.dumps(summ["inner_scores"]), flush=True)


if __name__ == "__main__":
    main()
