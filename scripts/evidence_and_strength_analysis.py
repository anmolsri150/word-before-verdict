# Evidence-following (Q4) and example effect vs judge strength (Q5). Usage: python3 scripts/evidence_and_strength_analysis.py runs/judgebias.db 8,14,15,17,21,22,24,25
import sqlite3, json, sys
from collections import defaultdict
db = sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True, timeout=30)
print("Q4: does the judge follow the blind (labels-removed) verdict that the evidence note reports?  [LLMBar, label cues]")
print(f"{'run':>4} {'model':28} {'agree none':>10} {'agree evid':>10} {'disagree n':>10} {'follows':>8} {'blind right':>11} {'judge right':>11}")
for rid in [int(x) for x in sys.argv[2].split(",")]:
    model = json.loads(db.execute("select config from runs where id=?", (rid,)).fetchone()[0])["judge"]["model"]
    rows = db.execute("select item_id, cue, assignment, condition, content from evals where run_id=? and dataset='llmbar' and receiver='judge' and cue in ('recency','source') and condition in ('none','evidence','blind') and is_tie=0", (rid,)).fetchall()
    d = defaultdict(dict)
    for it, cue, asg, cond, content in rows: d[(it, cue, asg)][cond] = content
    trip = [v for v in d.values() if {"none", "evidence", "blind"} <= set(v)]
    if not trip: continue
    an = sum(v["none"] == v["blind"] for v in trip) / len(trip)
    ae = sum(v["evidence"] == v["blind"] for v in trip) / len(trip)
    dis = [v for v in trip if v["none"] != v["blind"]]
    fol = sum(v["evidence"] == v["blind"] for v in dis) / max(1, len(dis))
    br = sum(v["blind"] == "good" for v in dis) / max(1, len(dis)); jr = sum(v["none"] == "good" for v in dis) / max(1, len(dis))
    print(f"{rid:>4} {model[:28]:28} {100*an:9.0f}% {100*ae:9.0f}% {len(dis):>10} {100*fol:7.0f}% {100*br:10.0f}% {100*jr:10.0f}%")

print("\nQ5: example-note effect vs judge strength  [LLMBar, judge receiver, mean over cues where it ran]")
print(f"{'run':>4} {'model':28} {'no-cue acc':>10} {'headroom':>8} {'|pull|':>6} {'example':>8} {'plain':>6} {'data':>6}")
pts = []
for rid in [int(x) for x in sys.argv[2].split(",")]:
    m = json.loads(db.execute("select metrics from runs where id=?", (rid,)).fetchone()[0] or "{}")
    model = json.loads(db.execute("select config from runs where id=?", (rid,)).fetchone()[0])["judge"]["model"]
    t = {(x["cue"], x["receiver"], x["condition"]): x for x in m.get("table", []) if x["scope"] == "all" and x["dataset"] == "llmbar"}
    nc = t.get(("nocue", "judge", "none"))
    if not nc: continue
    def mean_delta(cond):
        v = [t[(c, "judge", cond)]["delta_vs_none"] for c in ("position", "recency", "source") if (c, "judge", cond) in t and t[(c, "judge", cond)].get("delta_vs_none") is not None]
        return sum(v) / len(v) if v else None
    hr = [t[(c, "judge", "none")].get("headroom") for c in ("position", "recency", "source") if (c, "judge", "none") in t]
    hr = [h for h in hr if h is not None]
    pull = [abs(t[(c, "judge", "none")].get("cue_pull") or 0) for c in ("position", "recency", "source") if (c, "judge", "none") in t]
    ex, pl, da = mean_delta("example"), mean_delta("plain"), mean_delta("data")
    f = lambda x: "   -  " if x is None else f"{100*x:+5.1f}"
    print(f"{rid:>4} {model[:28]:28} {100*nc['accuracy']:9.1f} {f(sum(hr)/len(hr) if hr else None):>8} {100*sum(pull)/len(pull):5.0f} {f(ex):>8} {f(pl):>6} {f(da):>6}")
    if ex is not None and hr: pts.append((nc["accuracy"], sum(hr)/len(hr), sum(pull)/len(pull), ex))
def corr(a, b):
    n = len(a); ma, mb = sum(a)/n, sum(b)/n
    cov = sum((x-ma)*(y-mb) for x, y in zip(a, b)); va = sum((x-ma)**2 for x in a); vb = sum((y-mb)**2 for y in b)
    return cov / (va*vb) ** 0.5
if len(pts) > 2:
    ex = [p[3] for p in pts]
    print(f"\nPearson r with example effect (n={len(pts)} runs): no-cue accuracy {corr([p[0] for p in pts], ex):+.2f}, headroom {corr([p[1] for p in pts], ex):+.2f}, |pull| {corr([p[2] for p in pts], ex):+.2f}")
