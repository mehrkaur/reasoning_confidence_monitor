"""Merge runs/<name>/shard_*/traces.jsonl into runs/<name>/traces.jsonl (dataset order), keeping shard args."""
import glob, json, os, sys

for d in sys.argv[1:]:
    T = [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "shard_*", "traces.jsonl"))) for l in open(f)]
    src = json.load(open(glob.glob(os.path.join(d, "shard_*", "summary.json"))[0]))["args"]
    ref = src.get("score_only")
    order = list(dict.fromkeys(json.loads(l)["qid"] for l in open(os.path.join(ref, "traces.jsonl")))) if ref else []
    pos = {q: k for k, q in enumerate(order)}
    T.sort(key=lambda t: (pos.get(t["qid"], 0), t["arm"] != "control"))
    with open(os.path.join(d, "traces.jsonl"), "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in T)
    print(d, len(T))
