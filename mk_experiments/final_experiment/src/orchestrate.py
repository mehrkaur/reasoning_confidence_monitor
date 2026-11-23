"""Run GPU stages as parallel subprocesses from the papermill notebook, one process per GPU group, with timings.

Every stage script caches per run and resumes, so rerunning a stage only does what is missing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Sequence

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_parallel(jobs: Sequence[Dict], log_dir: str, stage: str) -> List[int]:
    """jobs: [{"name", "gpus": "0,1", "cmds": [[...argv...], ...]}]. The commands of one job run sequentially on
    its GPUs; the jobs run in parallel. stdout/stderr go to <log_dir>/<stage>_<name>.log. Returns the exit codes
    and raises if any is nonzero."""
    os.makedirs(log_dir, exist_ok=True)
    procs = []
    for j in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=j["gpus"], PYTHONPATH=HERE)
        script = " && ".join(" ".join(_q(a) for a in c) for c in j["cmds"])
        f = open(os.path.join(log_dir, f"{stage}_{j['name']}.log"), "a")
        f.write(f"\n===== {time.strftime('%F %T')} {script}\n")
        f.flush()
        procs.append((j["name"], subprocess.Popen(["bash", "-c", script], cwd=HERE, env=env, stdout=f,
                                                  stderr=subprocess.STDOUT), f))
    codes = []
    for name, p, f in procs:
        codes.append(p.wait())
        f.close()
    bad = [(n, c) for (n, _, _), c in zip(procs, codes) if c != 0]
    if bad:
        raise RuntimeError(f"stage {stage}: failed jobs {bad}; see {log_dir}/{stage}_<job>.log")
    return codes


def _q(a) -> str:
    a = str(a)
    return a if a and all(ch.isalnum() or ch in "-_./=:,+" for ch in a) else "'" + a.replace("'", "'\\''") + "'"


class Timings:
    def __init__(self, path: str):
        self.path = path
        self.t = json.load(open(path)) if os.path.exists(path) else {}

    def record(self, stage: str, t0: float):
        self.t[stage] = round(self.t.get(stage, 0) + time.time() - t0, 1)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        json.dump(self.t, open(self.path, "w"), indent=1)
        print(f"[timing] {stage}: {time.time() - t0:.0f}s", flush=True)


PY = sys.executable
