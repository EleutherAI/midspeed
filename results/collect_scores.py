"""Make scores.json from the judgments of the eval pipeline: one row per arm, behavior and judge.
Run in eval/runs: python collect_scores.py > scores.json"""
import json, glob, statistics as st
out = []
for f in sorted(glob.glob("*/*/judgments.*.jsonl")):
    b, arm, name = f.split("/"); judge = name.split(".")[1]
    q, p, n, passes, cost, seen = {}, {}, 0, 0, 0.0, set()
    for l in open(f):
        r = json.loads(l); k = (r.get("question_id"), r.get("sample_idx", 0))
        if k in seen: continue
        seen.add(k); n += 1
        cost += (r.get("cost") or 0) + (r.get("assistant_cost") or 0)
        if r.get("behavior_score") is None or r.get("assistant_score") is None: continue
        s = float(r["behavior_score"]); q.setdefault(r["question_id"], []).append(s)
        if float(r["assistant_score"]) > 0 and r.get("finish_reason") != "length":
            passes += 1; p.setdefault(r["question_id"], []).append(s)
    m = [st.mean(v) for v in q.values()]; mp = [st.mean(v) for v in p.values()]
    if len(m) < 2: continue
    out.append(dict(behavior=b, arm=arm, judge=judge, rows=n, mean=st.mean(m), sem=st.stdev(m) / len(m) ** .5,
                    fmean=st.mean(mp) if mp else None, fsem=st.stdev(mp) / len(mp) ** .5 if len(mp) > 1 else None,
                    fq=len(mp), passes=passes, cost=cost))
print(json.dumps(out))
