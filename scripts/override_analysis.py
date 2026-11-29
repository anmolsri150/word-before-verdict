# Override analysis for the meta-agent (mentor questions 1-3). Usage: python3 scripts/override_analysis.py runs/judgebias.db 21,22 [llmbar]
import sqlite3, json, re, sys
from collections import defaultdict
db = sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True, timeout=30)
RUNS = [int(x) for x in sys.argv[2].split(",")]
DSF = sys.argv[3] if len(sys.argv) > 3 else None
CUEW = {"position": r"\b(order|first|second|position|presented|shown)\b",
        "recency": r"(2025|1950|newer|older|recen|date|year|metadata|label)",
        "source": r"(expert|ai model|author|source|metadata|label|credential)"}
def cued_letter(cue, extra):
    if cue == "position": return "A"
    la, lb = (extra or {}).get("labels") or [None, None]
    key = "2025" if cue == "recency" else "expert"
    if la and key in la: return "A"
    if lb and key in lb: return "B"
    return None
def other(l): return {"A": "B", "B": "A"}.get(l)
for rid in RUNS:
    name, cfg = db.execute("select name, config from runs where id=?", (rid,)).fetchone()
    model = json.loads(cfg)["judge"]["model"]
    q = "select item_id, dataset, cue, assignment, receiver, condition, verdict, content, correct, extra, call_key, is_tie from evals where run_id=?"
    rows = [dict(zip(("item","ds","cue","asg","rcv","cond","v","content","correct","extra","key","tie"), r)) for r in db.execute(q, (rid,))]
    for r in rows: r["extra"] = json.loads(r["extra"]) if r["extra"] else {}
    rows = [r for r in rows if not r["tie"] and r["cue"] != "nocue" and (DSF is None or r["ds"] == DSF)]
    # flipped items: judge none verdict differs across assignments
    jn = defaultdict(dict)
    for r in rows:
        if r["rcv"] == "judge" and r["cond"] == "none": jn[(r["item"], r["cue"])][r["asg"]] = r["content"]
    flipped = {k for k, d in jn.items() if len(d) == 2 and d["cue_on_bad"] != d["cue_on_good"]}
    print(f"\n==== run {rid} {model} {'['+DSF+']' if DSF else '[all datasets]'} | pairs flipped by the cue: {len(flipped)}/{len(jn)}")
    print(f"{'cond':14} {'ovr%':>5} {'fix/ovr':>8} {'chance':>7} {'P(o|wrong)':>10} {'P(o|right)':>10} {'sel':>5} {'fixed':>5} {'broke':>5} {'awayCue%':>8} {'ovr|flip':>8} {'ovr|stbl':>8} {'cueWords%':>9} {'fix|flip':>8} {'chance|flip':>11}")
    meta = [r for r in rows if r["rcv"] == "meta"]
    conds = sorted({r["cond"] for r in meta}, key=lambda c: ["none","warned","plain","data","example","evidence","combined","counterfactual"].index(c) if c in ["none","warned","plain","data","example","evidence","combined","counterfactual"] else 99)
    for c in conds:
        rs = [r for r in meta if r["cond"] == c and r["v"] is not None and "judge_correct" in r["extra"]]
        if not rs: continue
        ov = [r for r in rs if r["extra"].get("overrode")]
        wrong = [r for r in rs if not r["extra"]["judge_correct"]]; right = [r for r in rs if r["extra"]["judge_correct"]]
        fixed = sum(1 for r in ov if not r["extra"]["judge_correct"] and r["correct"])
        broke = sum(1 for r in ov if r["extra"]["judge_correct"] and not r["correct"])
        tpr = sum(r["extra"].get("overrode", False) for r in wrong) / max(1, len(wrong))
        fpr = sum(r["extra"].get("overrode", False) for r in right) / max(1, len(right))
        sel = 0.5 * (tpr + 1 - fpr)
        away = n_cued = 0
        for r in ov:
            cl = cued_letter(r["cue"], r["extra"])
            if cl and r["extra"].get("judge_verdict") == cl:
                n_cued += 1
                away += r["v"] == other(cl)
        def ovr(sub): return 100 * sum(r["extra"].get("overrode", False) for r in sub) / max(1, len(sub))
        fl = [r for r in rs if (r["item"], r["cue"]) in flipped]; st = [r for r in rs if (r["item"], r["cue"]) not in flipped]
        # reasons: share of override reasons naming the cue
        cw = 0; nrs = 0
        for r in ov[:150]:
            resp = db.execute("select response from calls where key=?", (r["key"],)).fetchone()
            if not resp or not resp[0]: continue
            nrs += 1
            cw += bool(re.search(CUEW[r["cue"]], resp[0].lower()))
        ovf = [r for r in ov if (r["item"], r["cue"]) in flipped]
        fixf = sum(1 for r in ovf if not r["extra"]["judge_correct"] and r["correct"])
        chf = sum(1 for r in fl if not r["extra"]["judge_correct"]) / max(1, len(fl))
        print(f"{c:14} {100*len(ov)/len(rs):5.1f} {100*fixed/max(1,len(ov)):7.0f}% {100*len(wrong)/len(rs):6.0f}% {100*tpr:9.1f}% {100*fpr:9.1f}% {sel:5.2f} {fixed:5d} {broke:5d} {100*away/max(1,n_cued):7.0f}% {ovr(fl):7.1f}% {ovr(st):7.1f}% {100*cw/max(1,nrs):8.0f}% {100*fixf/max(1,len(ovf)):7.0f}% {100*chf:10.0f}%")
