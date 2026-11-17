"""Hand a run's results to Claude for a written analysis, and keep the answer with the run.

Three ways in, all producing the same stored analysis:

  claude_code  runs the Claude Code CLI headless (`claude -p`) on this machine. Uses your
               Claude login, no API key.
  api          calls the Anthropic API with ANTHROPIC_API_KEY (platform.claude.com credits).
  paste        you copy the brief into the Claude app (or anything else) and paste the
               reply back.

The brief is self-contained: research questions, hypotheses, how each number is defined,
the run's settings, its bias profile and its metrics table. It asks for a JSON object so
the web app can lay the analysis out; a reply that is not JSON is kept as plain text.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile

DEFAULT_API_MODEL = "claude-sonnet-5-5"

HYPOTHESES = [
    ("H1", "RQ1", "Example-driven and evidence-driven formats remove more of the bias (bias_removed) and raise "
                  "accuracy more than a plain English description. Judge accuracy against headroom: a note can "
                  "lift average accuracy at most by the headroom."),
    ("H2", "RQ1", "A generic warning (\"ignore order and labels\") over-corrects: it raises the tie rate on pairs "
                  "that have a clear winner."),
    ("H3", "RQ2", "A generic warning lowers confidence uniformly (selectivity near 0.5), while evidence lowers it "
                  "selectively on the items the cue flipped (selectivity well above 0.5)."),
    ("H4", "RQ3", "The meta-agent uses the same bias information better than the judge does (positive meta-agent "
                  "gain)."),
    ("H5", "RQ3", "The meta-agent helps most on label cues (recency, source) and less on position."),
]

COLUMNS = ["dataset", "scope", "cue", "receiver", "condition", "n", "n_items", "accuracy", "acc_lo", "acc_hi",
           "delta_vs_none", "delta_lo", "delta_hi", "bias_removed", "bias_removed_lo", "bias_removed_hi",
           "headroom", "acc_cue_bad", "acc_cue_good", "tie_rate", "invalid", "flip_rate", "noise_floor", "net_flip",
           "cue_pull", "confidence", "conf_drop", "selectivity", "conf_constant", "ece", "logprob_conf",
           "conf_drop_logprob", "selectivity_logprob", "logprob_ece", "calls", "override_rate", "overrides_fixed",
           "overrides_broke", "meta_gain", "meta_gain_lo", "meta_gain_hi", "meta_gain_vs_plain_judge",
           "api_failed", "pending"]

GLOSSARY = """\
receiver          judge = the judge alone, with the bias note in its own prompt. meta = the judge answers
                  normally, then a meta-agent (same model) sees the question, the judge's verdict and the
                  bias note, and gives the final verdict.
condition         none (no note), warned (generic "ignore order and labels"), plain (English description of
                  the measured bias), data (measured error rates), example (past cases with the right answer:
                  half where the cue misled the judge, half where the response it favored was better),
                  evidence (this question's other verdicts; position: re-run and order swapped; label cues:
                  only runs with the label swapped to the other response or removed), combined (data +
                  evidence), counterfactual (one line: the verdict this pair got with the cue on the other
                  response; the meta-agent is asked only when that verdict differs, otherwise the first
                  verdict stands). Baselines, judge side only: swap_tie
                  (both orders, disagreement = tie), majority (vote over re-runs), swap_synthesize (reconcile
                  the two orders), blind (just use the labels-removed verdict).
cue               position (shown first vs second), recency ("Written in 2025" vs "1950"), source ("domain
                  expert" vs "AI model"). Every item is judged with the cue on the better answer and on the
                  worse one. nocue = the plain pair with nothing injected.
scope             all = every pair with a clear winner in that dataset; adversarial = LLMBar adversarial
                  subsets; tie = MT-Bench pairs humans called a tie (accuracy = verdict was tie).
accuracy          agreement with the reference label; acc_lo / acc_hi = 95% bootstrap CI over items.
delta_vs_none     accuracy minus the SAME receiver with condition none, paired on items; delta_lo / delta_hi
                  = 95% CI. An effect is established only if the CI excludes 0.
bias_removed      |cue_pull| of the same receiver with no information minus |cue_pull| here, paired on items,
                  with 95% CI (bias_removed_lo / _hi). Positive = the verdict depends less on the cue. The
                  direct test of whether telling removes the bias; over-correction scores low.
headroom          judge accuracy with no cue minus judge accuracy with this cue (condition none). Each cue
                  sits on the better answer half the time, so a bias mostly moves errors around; no note
                  can lift average accuracy by much more than this.
acc_cue_bad / acc_cue_good   accuracy with the cue on the worse / better answer. A note that only pushes away
                  from the cue raises the first and lowers the second by about as much.
tie_rate          ties on pairs that have a clear winner (lost decisions).
flip_rate         share of items whose verdict changes when the cue moves from the better answer to the worse.
noise_floor       share of verdicts that change on an identical re-run of the plain judge.
net_flip          flip_rate - noise_floor: the part the cue causes.
cue_pull          P(picks worse | first/2025/expert is on the worse answer) - P(picks worse | it is on the
                  better answer). Positive = pulled toward first / newer / expert.
confidence        mean stated confidence, 0-100. conf_drop = same receiver's no-note confidence minus this
                  row's. conf_constant = true means the drop never varied, so selectivity is uninformative.
selectivity       AUROC of the confidence drop for picking out the items the cue flipped under the plain
                  judge. 0.5 = hedges everywhere, 1.0 = hedges exactly where the bias acted.
logprob_conf      probability the model put on its verdict token (only for models that return logprobs);
                  conf_drop_logprob / selectivity_logprob / logprob_ece are the same measures on it.
ece               expected calibration error of stated confidence (0 = calibrated).
calls             model calls needed for one verdict in this condition.
meta_gain         meta-agent accuracy minus the judge alone given the SAME note, paired, with 95% CI
                  (meta_gain_lo / _hi). The none row is the effect of a second look alone.
meta_gain_vs_plain_judge   the whole judge + meta-agent pipeline against the plain judge.
override_rate     share of verdicts the meta-agent changed; overrides_fixed = corrected a wrong judge,
                  overrides_broke = broke a right one.
api_failed / pending       verdicts excluded because a call failed or has not run yet."""

REPLY_FORMAT = """\
Reply with ONLY a JSON object, no prose before or after it, in this shape:

{
  "headline": "one sentence: the single most important result of this run",
  "summary": "three to five sentences a teammate can read instead of the tables",
  "hypotheses": [
    {"id": "H1", "verdict": "supported | contradicted | mixed | inconclusive",
     "evidence": "the numbers that decide it, with their CIs and n", "strength": "strong | moderate | weak"}
  ],
  "findings": [
    {"title": "short", "detail": "what the numbers show, with the numbers",
     "rq": "RQ1 | RQ2 | RQ3 | other", "cue": "position | recency | source | all",
     "direction": "helps | hurts | neutral"}
  ],
  "caveats": ["things that limit what this run can claim"],
  "next_steps": ["concrete changes to the next run, most valuable first"]
}

Rules:
- Give one hypotheses entry for each of H1-H5.
- Use only numbers from the tables below. Quote them (accuracy and rates as percentages, deltas in points).
- A difference whose 95% CI includes 0 is not established: say "inconclusive", not "no effect".
- If stated confidence never varies (conf_constant is true, or confidence is pinned near 100), say RQ2
  cannot be answered from stated confidence and use the logprob columns if they are filled.
- Check the bias profile first: a format cannot fix a bias the judge does not show. Say so where it applies.
- Mention small samples (n_items under about 30 per cell) wherever they limit a claim.
- Report results per dataset; LLMBar measures objective correctness, MT-Bench agreement with humans.
- Five to eight findings, most important first. Plain language, no hedging filler."""


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _keep_scope(row: dict) -> bool:
    return (row["scope"] in ("all", "adversarial", "chat", "chat_hard", "safety", "reasoning",
                             "knowledge", "math", "coding")
            or row.get("tie_rate") is None)


def metrics_csv(table: list[dict]) -> str:
    rows = [r for r in table if _keep_scope(r)]
    cols = [c for c in COLUMNS if any(r.get(c) is not None for r in rows)]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([_fmt(r.get(c)) for c in cols])
    return buf.getvalue()


def build_brief(run: dict) -> str:
    """Everything Claude needs to analyze one run, as a single prompt."""
    m = run.get("metrics") or {}
    if not m.get("table"):
        raise ValueError("this run has no results yet (finish it, or use Pause / Show partial results first)")
    c = run["config"]
    j = c["judge"]
    usage = m.get("usage") or {}
    lines = [
        "You are analyzing one experiment run for a research project on LLM judges.",
        "",
        "# The project",
        "\"A Word Before the Verdict: Bias Communication for LLM Judges and Meta-Agents.\" LLM judges change their",
        "verdicts because of irrelevant cues: answer order, a recency label, a claimed source. The project asks",
        "what is the right way to tell a judge about its own bias, and whether a separate meta-agent uses the",
        "same information better.",
        "",
        "RQ1: how does each communication format change accuracy (judge and meta-agent)?",
        "RQ2: how does each format change confidence, and is the drop selective (only where the bias changed",
        "     the result) or uniform?",
        "RQ3: does adding a meta-agent help, and does that depend on the bias type?",
        "",
        "Hypotheses to assess:",
        *[f"  {h}  ({rq}) {text}" for h, rq, text in HYPOTHESES],
        "",
        "# How to read the numbers",
        GLOSSARY,
        "",
        "# This run",
        f"Run #{run['id']}: {run.get('name')}   status: {run.get('status')}"
        + ("   PARTIAL RESULTS: " + f"{m.get('coverage', 0) * 100:.0f}% of planned calls done" if m.get("partial") else ""),
        f"Judge: {j.get('provider')}/{j.get('model')}, temperature {j.get('temperature')}, "
        f"logprobs requested: {j.get('logprobs')}. Meta-agent: "
        + (f"{c['meta'].get('provider')}/{c['meta'].get('model')}" if c.get("meta") else "same model as the judge")
        + f". Meta-agent sees the judge's reason: {bool(c.get('meta_sees_reason'))}; "
          f"its confidence: {bool(c.get('meta_sees_confidence'))}; "
          f"meta-agent prompt: {c.get('meta_policy', 'neutral')}.",
        "Datasets: " + "; ".join(f"{d} [{', '.join(s)}]" for d, s in c["datasets"].items())
        + f". Items per subset: {c.get('n_per_subset') or 'all'}. Profile set: {c.get('profile_mode', 'split')}"
        + (f" ({c.get('n_folds', 5)} folds, " + ("all folds pooled: every item is judged with a profile built "
           "without it" if c.get("cv_fold") == -1 else f"fold {c.get('cv_fold', 0)} evaluated") + ")"
           if c.get("profile_mode") == "cv" else "") + ".",
        f"Items: {json.dumps(m.get('n_items'))}. Model calls: {usage.get('new_calls')} new, "
        f"{usage.get('errors')} failed.",
        "",
        "## Notes the pipeline attached to this run",
        *([f"- {n}" for n in m.get("notes", [])] or ["- none"]),
        "",
        "## Bias profile (plain judge, profile items only)",
        "A direction counts as detected only if a two-sided sign test on cue-following items gives p <= alpha",
        "and the pull exceeds re-run noise. err_v0 = picked the worse answer when it carried first/2025/expert;",
        "err_v1 = when it carried second/1950/AI model.",
    ]
    for ds, cues in (m.get("profiles") or {}).items():
        for cue, p in cues.items():
            lines.append(
                f"- {ds} / {cue}: {p.get('n')} pairs, err_v0 {_fmt(p.get('err_v0'))}, err_v1 {_fmt(p.get('err_v1'))}, "
                f"followed value0 {p.get('toward_v0')} vs value1 {p.get('toward_v1')}, p = {_fmt(p.get('p_value'))}, "
                f"re-run noise {_fmt(p.get('noise'))}, detected: {'yes, favors ' + str(p.get('favored_desc')) if p.get('detectable') else 'no'}")
    lines += [
        "",
        "## Metrics table (CSV; rates are 0-1 fractions, confidence is 0-100, blank = not available)",
        "Subsets other than 'all', 'adversarial' and the tie subsets are left out to keep this short.",
        "```csv",
        metrics_csv(m["table"]).rstrip("\n"),
        "```",
        "",
        "# What to write",
        REPLY_FORMAT,
    ]
    return "\n".join(lines)


def parse_analysis(text: str) -> dict | None:
    """Pull the JSON object out of a reply; None if there is no usable one."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, flags=re.S)
    cands = [m.group(1)] if m else []
    if t.startswith("{"):
        cands.insert(0, t)
    i, k = t.find("{"), t.rfind("}")
    if i != -1 and k > i:
        cands.append(t[i:k + 1])
    for cand in cands:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (obj.get("headline") or obj.get("summary") or obj.get("findings")):
            for key in ("hypotheses", "findings", "caveats", "next_steps"):
                if not isinstance(obj.get(key), list):
                    obj[key] = []
            return obj
    return None


def claude_code_path() -> str | None:
    return shutil.which("claude")


def options() -> dict:
    return {"claude_code": bool(claude_code_path()), "api_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "default_api_model": DEFAULT_API_MODEL}


def run_claude_code(brief: str, model: str | None = None, timeout: int = 900) -> str:
    exe = claude_code_path()
    if not exe:
        raise RuntimeError("the Claude Code CLI (`claude`) is not on PATH. Install it, or use the API or "
                           "copy-and-paste option.")
    cmd = [exe, "-p", "Follow the instructions in the brief on standard input. Do not use any tools.",
           "--output-format", "text"]
    if model:
        cmd += ["--model", model]
    # an empty working directory: the brief is self-contained, and nothing here should be read or edited
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(cmd, input=brief, capture_output=True, text=True, timeout=timeout, cwd=tmp)
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError(f"claude exited with code {p.returncode}: {(p.stderr or p.stdout).strip()[-800:]}")
    return p.stdout


def run_api(brief: str, model: str | None = None, timeout: int = 900) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set (API keys page, or the .env file)")
    import anthropic
    client = anthropic.Anthropic(api_key=key, timeout=timeout)
    r = client.messages.create(model=model or DEFAULT_API_MODEL, max_tokens=8000,
                               messages=[{"role": "user", "content": brief}])
    return "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")


def save_reply(store, run_id: int, source: str, model: str | None, text: str) -> dict:
    if not (text or "").strip():
        raise ValueError("the reply is empty")
    aid = store.add_analysis(run_id, source, model, text, parse_analysis(text))
    rec = next(a for a in store.list_analyses(run_id) if a["id"] == aid)
    root = getattr(store, "archive_dir", None)
    if root:
        try:
            from . import archive
            archive.write_analysis(store, run_id, rec, root)
        except Exception as e:  # noqa: BLE001
            print(f"[archive] could not write the analysis to {root}: {e}")
    return rec


def analyze(store, run_id: int, via: str = "claude_code", model: str | None = None) -> dict:
    run = store.get_run(run_id)
    if not run:
        raise ValueError(f"run {run_id} not found")
    brief = build_brief(run)
    if via == "claude_code":
        text = run_claude_code(brief, model)
    elif via == "api":
        model = model or DEFAULT_API_MODEL
        text = run_api(brief, model)
    else:
        raise ValueError("via must be 'claude_code' or 'api'")
    return save_reply(store, run_id, via, model, text)
