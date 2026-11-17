"""Run one model job in a fresh process (avoids MPS memory build-up across models) and write the same cache
files the notebook reads. Usage: python scripts/precompute.py lineup <model> | A | probe | monitor <role> <iso|full>"""
import os, sys, time
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5"); os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
sys.path.insert(0, os.path.abspath(".")); import numpy as np, utils as U
ns = {}
src = open("scripts/make_nb.py").read()
cfg = src.split('A_MODEL = "')[0][-1:] + 'A_MODEL = "' + src.split('A_MODEL = "')[1].split('print("device:"')[0]
exec("SEED = 0\n" + cfg, ns)
A_MODEL, MONITORS, LINEUP_N, PROBE_N, MAX_NEW_TOKENS, QUESTION, SEED = (ns[k] for k in
    ["A_MODEL", "MONITORS", "LINEUP_N", "PROBE_N", "MAX_NEW_TOKENS", "QUESTION", "SEED"])
C = "cache"; job = sys.argv[1]; t = time.time()
if job == "lineup":
    name = sys.argv[2]; path = f"{C}/lineup_n{LINEUP_N}.pkl"; lineup = U.cache_load(path) or {}
    if name not in lineup:
        probs = U.load_gsm8k("test", LINEUP_N, SEED); model, tok = U.load_model(name)
        outs = U.generate_batch(model, tok, name, [U.A_PROMPT.format(q=p["question"]) for p in probs], MAX_NEW_TOKENS, batch_size=4)
        preds = [U.extract_answer(o) for o in outs]
        lineup = U.cache_load(path) or {}
        lineup[name] = {"params_B": U.n_params(model) / 1e9, "acc": float(np.mean([U.num_eq(a, p["gold"]) for a, p in zip(preds, probs)])),
                        "preds": preds, "outputs": outs, "sec": time.time() - t}
        U.cache_save(lineup, path)
elif job == "A":
    if U.cache_load(f"{C}/A_run.pkl") is None:
        model, tok = U.load_model(A_MODEL)
        r = U.analyze_run(model, tok, A_MODEL, QUESTION, max_new_tokens=800)
        r["forced_answer_prob"] = U.forced_answer_probs(model, tok, r); U.cache_save(r, f"{C}/A_run.pkl")
elif job == "probe":
    path = f"{C}/probe_runs_n{PROBE_N}.pkl"
    if U.cache_load(path) is None:
        probs = U.load_gsm8k("train", PROBE_N, SEED); model, tok = U.load_model(A_MODEL)
        outs = U.generate_batch(model, tok, A_MODEL, [U.A_PROMPT.format(q=p["question"]) for p in probs], MAX_NEW_TOKENS, batch_size=8)
        runs = []
        for p, o in zip(probs, outs):
            r = U.analyze_run(model, tok, A_MODEL, p["question"], gen_text=o)
            if r["steps"]:
                runs.append({"id": p["id"], "correct": U.num_eq(r["final_answer"], p["gold"]), "hidden": r["hidden"], "n_steps": len(r["steps"])})
        U.cache_save(runs, path)
elif job == "monitor":
    role, mode = sys.argv[2], sys.argv[3]; path = f"{C}/monitor_{role}_{mode}.pkl"
    if U.cache_load(path) is None:
        steps = U.cache_load(f"{C}/A_run.pkl")["steps"]
        rows = U.run_monitor(MONITORS[role], QUESTION, steps, mode == "full")
        for r in rows: r["role"] = role
        U.cache_save(rows, path)
print(job, sys.argv[2:], f"{time.time() - t:.0f}s", flush=True)
