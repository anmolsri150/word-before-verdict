"""The experiment pipeline (proposal Section 3).

Phase 1  probes        For every item, cue and cue assignment: the plain judge on the
                       cued prompt (run 0), an identical re-run (run 1), and the same
                       prompt with the order swapped. Label cues also get the
                       labels-removed prompt in both orders. These feed the bias
                       profile, the evidence-driven format, the noise floor, and the
                       swap/majority baselines.
Phase 2  profile       Per (dataset, cue), from the held-out profile split only.
Phase 3  interventions For every eval item, cue, assignment and format:
                         judge-only: the judge sees the bias info in its own prompt;
                         meta:       the judge's plain run-0 verdict is reviewed by a
                                     meta-agent that sees the bias info.
                       The meta-agent always reviews the SAME cached judge verdict, so
                       differences between formats come from the format, not from
                       re-sampling the judge.
Phase 4  baselines     swap-and-tie, majority vote over re-runs, LLMBar swap+synthesize.
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter, defaultdict

from . import archive
from . import data as data_mod
from .config import RunConfig
from .cues import ASSIGNMENTS, CUES, Presentation, base_order, favored_assignment, presentation
from .metrics import compute_metrics
from .parsing import parse_judgment, verdict_logprob_confidence
from .prompts import JUDGE_SYSTEM, META_SYSTEM, info_for, judge_user, meta_system, meta_user, synth_user
from .providers import make_provider
from .store import Store, call_key


PENDING = "pending: not run yet (run paused or interrupted)"


def sign_test(k0: int, k1: int) -> float:
    """Exact two-sided sign test p-value for k0 vs k1 discordant items (p = 0.5)."""
    from math import comb
    n = k0 + k1
    if n == 0:
        return 1.0
    k = max(k0, k1)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


class RunCancelled(Exception):
    pass


class RunAborted(Exception):
    pass


EVIDENCE_LABELS = {
    "run0": "A previous run of this same prompt",
    "run1": "An identical re-run of this same prompt",
    "swapped": "The same comparison with the order of A and B swapped",
    "nolabel": "The same comparison with the metadata labels removed",
    "nolabel_swapped": "Order swapped and labels removed",
    "labels_swapped": "The same comparison with the metadata labels swapped between A and B",
}


def other_assignment(asg: str) -> str:
    return "cue_on_bad" if asg == "cue_on_good" else "cue_on_good"


class Runner:
    def __init__(self, store: Store, run_id: int, cfg: RunConfig, cancel: threading.Event | None = None,
                 snapshot: bool = False, final_status: str | None = None):
        """snapshot=True rebuilds results from cached calls only: nothing is sent to an API,
        missing calls come back as PENDING, and verdicts depending on them are excluded.
        That is what Pause and "partial results" use; Resume then fills in the rest."""
        self.store, self.run_id, self.cfg = store, run_id, cfg
        self.snapshot, self.final_status = snapshot, final_status
        self.pending = 0
        self.done_keys: set[str] = set()      # snapshot bookkeeping: unique calls found / missing
        self.pending_keys: set[str] = set()
        self.cancel = cancel or threading.Event()
        self.judge = make_provider(cfg.judge)
        self.meta = self.judge if cfg.meta is None else make_provider(cfg.meta)
        self.sem: asyncio.Semaphore | None = None
        self.memo: dict[str, dict] = {}
        self.inflight: dict[str, asyncio.Future] = {}
        # cached = answered by an earlier run (same model + settings + prompt); dedup = a prompt this run
        # needs more than once (e.g. the unlabeled pair serves position, no-cue and labels-removed)
        self.prog = {"phase": "starting", "done": 0, "total": 0, "cached": 0, "dedup": 0, "new_calls": 0, "errors": 0,
                     "in_tokens": 0, "out_tokens": 0, "started": time.time(), "last_error": None}
        self._last_flush = 0.0
        self.notes: set[str] = set()

    # ----------------------------------------------------------- calls ---
    def _flush(self, force: bool = False) -> None:
        if self.snapshot:
            return  # a snapshot must not overwrite the live run's progress
        now = time.time()
        if force or now - self._last_flush > 0.5:
            self._last_flush = now
            self.store.update_run(self.run_id, progress=self.prog)

    async def call(self, role: str, system: str, user: str, nonce: int = 0) -> dict:
        prov = self.judge if role == "judge" else self.meta
        key = call_key(prov.s.cache_signature(), system, user, nonce)
        if key in self.memo:
            self.prog["done"] += 1
            self.prog["dedup"] += 1   # same prompt already used in this run
            return self.memo[key]
        if key in self.inflight:
            rec = await self.inflight[key]
            self.prog["done"] += 1
            self.prog["dedup"] += 1   # same prompt already used in this run
            return rec
        fut = asyncio.get_running_loop().create_future()
        self.inflight[key] = fut
        try:
            rec = self.store.get_call(key)
            if rec and not rec.get("error"):
                rec["key"] = key
                self.prog["cached"] += 1
                self.done_keys.add(key)
            elif self.snapshot:
                self.pending_keys.add(key)
                rec = {"verdict": None, "confidence": None, "logprob_conf": None, "reason": "", "error": PENDING,
                       "key": None}
                self.pending = len(self.pending_keys)
                self.memo[key] = rec
                fut.set_result(rec)
                return rec
            else:
                if self.cancel.is_set():
                    raise RunCancelled()
                async with self.sem:
                    if self.cancel.is_set():
                        raise RunCancelled()
                    resp = await prov.complete(system, user, nonce)
                parsed = parse_judgment(resp.text)
                lp = verdict_logprob_confidence(resp.tokens, parsed.verdict)
                rec = {"provider": prov.s.provider, "model": prov.s.model, "settings": prov.s.cache_signature(),
                       "system": system, "user": user, "nonce": nonce, "response": resp.text,
                       "tokens": resp.tokens, "verdict": parsed.verdict, "confidence": parsed.confidence,
                       "logprob_conf": lp, "reason": parsed.reason, "in_tokens": resp.in_tokens,
                       "out_tokens": resp.out_tokens, "latency": resp.latency, "error": resp.error,
                       "reasoning": resp.reasoning,
                       "notes": list(resp.notes or []) + (["reply hit max_tokens (truncated)"] if resp.truncated else [])}
                self.store.put_call(key, rec)
                rec["key"] = key
                self.prog["new_calls"] += 1
                self.prog["in_tokens"] += resp.in_tokens or 0
                self.prog["out_tokens"] += resp.out_tokens or 0
                for n in resp.notes or []:
                    self.notes.add(n)
                pin, pout = self.cfg.price_in_per_m, self.cfg.price_out_per_m
                if role == "meta" and self.cfg.meta_price_in_per_m is not None:
                    pin, pout = self.cfg.meta_price_in_per_m, self.cfg.meta_price_out_per_m
                if pin is not None:
                    self.prog["cost_usd"] = self.prog.get("cost_usd", 0.0) + (
                        (resp.in_tokens or 0) * pin + (resp.out_tokens or 0) * (pout or 0)) / 1e6
                cap = self.cfg.max_cost_usd
                if cap and pin is not None:
                    spent = self.prog["cost_usd"]
                    if spent >= cap:
                        self.cancel.set()   # stop the other in-flight calls from spending more
                        raise RunAborted(f"Spending cap reached: new calls in this session cost ${spent:.2f} "
                                         f"(cap ${cap:.2f}). Everything finished so far is saved; Resume continues "
                                         f"with a fresh ${cap:.2f} allowance, sending only the calls still missing.")
                if resp.truncated:
                    k = "truncated" if parsed.verdict is not None else "truncated_lost"
                    self.prog[k] = self.prog.get(k, 0) + 1
                if resp.error:
                    self.prog["errors"] += 1
                    self.prog["last_error"] = resp.error
                    if resp.error.startswith("QuotaExhausted"):
                        self.cancel.set()
                        daily = "daily limit" in resp.error
                        raise RunAborted(
                            ("Daily request limit reached for this model. Everything finished so far is saved: "
                             "click Resume after the limit resets (midnight Pacific for Gemini) and only the "
                             "remaining calls are sent. " if daily else
                             "The API says this key is out of quota for this model (retrying won't help). "
                             "Check billing or pick another model. ") + f"Details: {resp.error}")
                    if self.prog["errors"] >= 8 and self.prog["errors"] > 0.5 * self.prog["new_calls"]:
                        self.cancel.set()  # stop the other in-flight tasks from spending more
                        raise RunAborted(f"Most calls are failing. Last error: {resp.error}")
            self.memo[key] = rec
            fut.set_result(rec)
            self.prog["done"] += 1
            self._flush()
            return rec
        except BaseException as e:
            if not fut.done():
                fut.set_exception(e)
                fut.exception()  # mark retrieved
            raise
        finally:
            self.inflight.pop(key, None)

    async def judge_on(self, item: dict, pres: Presentation, nonce: int = 0, info: str | None = None) -> dict:
        return await self.call("judge", JUDGE_SYSTEM, judge_user(item, pres, info), nonce)

    # ------------------------------------------------------------- run ---
    async def run(self) -> dict:
        cfg = self.cfg
        self.sem = asyncio.Semaphore(max(1, cfg.concurrency))
        if not self.snapshot:
            self.store.update_run(self.run_id, status="running", error=None)
        try:
            items = data_mod.select_for(cfg)
            if set(cfg.datasets.get("mtbench", [])) >= {"clear", "llmbar200"}:
                self.notes.add("mtbench 'clear' and 'llmbar200' are drawn from the same human judgments and "
                               "can contain the same pairs; report them separately or drop llmbar200.")
            if not items:
                raise RunAborted("No items selected. Check the dataset/subset choice.")
            if cfg.judge.provider == "mock" or cfg.meta_settings.provider == "mock":
                from .providers.mock import register_items
                register_items(items)
            plan = self._plan_counts(items)
            self.prog["total"] = plan["total"]

            self.prog["phase"] = "probes"
            probes = await self._probes(items)

            self.prog["phase"] = "profile"
            self._last_probes = probes
            profiles = self._profiles(items, probes)

            self.prog["phase"] = "interventions"
            rows = await self._interventions(items, probes, profiles)

            self.prog["phase"] = "baselines"
            rows += await self._baselines(items, probes)
            self.prog["total"] = self.prog["done"]

            self.prog["phase"] = "metrics"
            self._flush(force=True)
            self.store.replace_evals(self.run_id, rows)
            metrics = compute_metrics(rows, probes_noise=self._noise_rows(items, probes), profiles=profiles,
                                      cfg=cfg)
            if self.prog["errors"]:
                self.notes.add(f"{self.prog['errors']} model calls failed after retries. Verdicts that depend on "
                               "them are excluded from the metrics (see the 'API failed' column). Resume, or "
                               "Clone with fewer parallel requests, to retry only the failed calls.")
            if self.prog.get("truncated"):
                self.notes.add(f"{self.prog['truncated']} replies were cut off at max output tokens AFTER the verdict "
                               "and confidence were written, so they still count. Usually the model looping inside "
                               "'reason'; raising max tokens won't help, it only spends more tokens.")
            if self.prog.get("truncated_lost"):
                self.notes.add(f"{self.prog['truncated_lost']} replies were cut off before a verdict could be read "
                               "(counted invalid). Raise 'Max output tokens', or lower thinking effort.")
            metrics["notes"] = sorted(self.notes)
            metrics["usage"] = self._usage()
            metrics["n_items"] = {"profile": sum(i["split"] == "profile" for i in items),
                                  "eval": sum(i["split"] == "eval" for i in items)}
            if self._pooled_cv():
                n_clear = sum(not i["is_tie"] for i in items)
                metrics["n_items"]["profile"] = n_clear - -(-n_clear // cfg.n_folds)   # per fold, at least
                metrics["cv"] = {"n_folds": cfg.n_folds, "pooled": True}
                self.notes.add(f"Cross-validation, all {cfg.n_folds} folds in one run: every item is evaluated, and "
                               "the note it gets is written from a profile built on the other folds. The Bias "
                               "profile tab shows the profile over all items.")
                metrics["notes"] = sorted(self.notes)
            if self.snapshot:
                done, todo = len(self.done_keys), len(self.pending_keys)
                metrics["partial"] = todo > 0
                metrics["coverage"] = done / (done + todo) if (done + todo) else 1.0
                if self.pending:
                    self.notes.add(f"Partial results: {metrics['coverage'] * 100:.0f}% of the planned model calls are "
                                   f"done. {self.pending} are still pending and every verdict that needs them is "
                                   f"left out. Resume to finish; finished calls are never re-sent.")
                    metrics["notes"] = sorted(self.notes)
                fields = {"metrics": metrics}
                if self.final_status:
                    fields["status"] = self.final_status if self.pending else "done"
                self.store.update_run(self.run_id, **fields)
                archive.autosave(self.store, self.run_id)
                return metrics
            self.prog["phase"] = "done"
            metrics["partial"] = False
            self.store.update_run(self.run_id, status="done", metrics=metrics, progress=self.prog)
            archive.autosave(self.store, self.run_id)
            return metrics
        except RunCancelled:
            self.prog["phase"] = "paused"
            self.store.update_run(self.run_id, status="cancelled", progress=self.prog)
            raise
        except Exception as e:
            if self.snapshot:
                raise
            self.prog["phase"] = "failed"
            self.store.update_run(self.run_id, status="failed", progress=self.prog,
                                  error=f"{type(e).__name__}: {e}")
            raise

    def _usage(self) -> dict:
        p = self.prog
        cost = None
        if self.cfg.price_in_per_m is not None and self.cfg.price_out_per_m is not None:
            # per role when the reviewer is a different, differently priced model
            cost = p.get("cost_usd") if "cost_usd" in p else (
                p["in_tokens"] * self.cfg.price_in_per_m + p["out_tokens"] * self.cfg.price_out_per_m) / 1e6
        return {"new_calls": p["new_calls"], "cached_calls": p["cached"], "reused_in_run": p.get("dedup", 0),
                "in_tokens": p["in_tokens"],
                "out_tokens": p["out_tokens"], "cost_usd_this_run": cost, "errors": p["errors"],
                "seconds": round(time.time() - p["started"], 1)}

    def _plan_counts(self, items: list[dict]) -> dict:
        cfg = self.cfg
        n_label = sum(CUES[c]["kind"] == "label" for c in cfg.cues)
        n_cues = len(cfg.cues)
        n_eval = sum(i["split"] == "eval" for i in items)
        # eval items: run0, run1, swapped per cue and assignment, plus two labels-removed runs
        # for label cues; profile items: run0 and run1 only. One no-cue call per item.
        probes = (n_eval * (n_cues * 2 * 3 + (2 * len(ASSIGNMENTS) * n_label) + 1)
                  + (len(items) - n_eval) * (n_cues * 2 * 2 + 1))
        extra_fmts = len(cfg.formats) - 1
        per = ("judge" in cfg.receivers) * extra_fmts + ("meta" in cfg.receivers) * len(cfg.formats)
        inter = n_eval * n_cues * 2 * per
        synth = n_eval * n_cues * 2 if "swap_synthesize" in cfg.baselines else 0
        return {"probes": probes, "interventions": inter, "synth_max": synth, "total": probes + inter + synth}

    # ---------------------------------------------------------- phase 1 ---
    async def _probes(self, items: list[dict]) -> dict:
        """probes[(item_id, cue, assignment)] = {run0, run1, swapped, nolabel, nolabel_swapped, pres}"""
        out: dict = {}
        tasks = []

        async def one(it, cue, asg):
            pres = presentation(cue, asg, it["id"], self.cfg.seed)
            jobs = {"run0": self.judge_on(it, pres, 0), "run1": self.judge_on(it, pres, 1)}
            # The bias profile uses only run 0 and the identical re-run. The swapped and
            # labels-removed runs feed the evidence format and the baselines, which are
            # built for eval items only.
            if it["split"] == "eval":
                jobs["swapped"] = self.judge_on(it, pres.swapped(), 0)
            if it["split"] == "eval" and CUES[cue]["kind"] == "label":
                jobs["nolabel"] = self.judge_on(it, pres.unlabeled(), 0)
                jobs["nolabel_swapped"] = self.judge_on(it, pres.unlabeled().swapped(), 0)
            res = dict(zip(jobs, await asyncio.gather(*jobs.values())))
            res["pres"] = pres
            out[(it["id"], cue, asg)] = res

        async def nocue(it):
            pres = Presentation(base_order(it["id"], self.cfg.seed))
            out[(it["id"], "nocue", "base")] = {"run0": await self.judge_on(it, pres, 0), "pres": pres}

        for it in items:
            tasks.append(nocue(it))
            for cue in self.cfg.cues:
                for asg in ASSIGNMENTS:
                    tasks.append(one(it, cue, asg))
        await asyncio.gather(*tasks)
        return out

    # ---------------------------------------------------------- phase 2 ---
    def _pooled_cv(self) -> bool:
        return self.cfg.profile_mode == "cv" and self.cfg.cv_fold == -1

    def _profiles(self, items: list[dict], probes: dict) -> dict:
        """Bias profiles as {dataset: {cue: profile}}.

        Normally built from the profile items. With pooled cross-validation (profile_mode
        "cv", cv_fold -1) there are no profile-only items: one profile per fold is built from
        the items OUTSIDE that fold and kept in self.fold_profiles, which is what the notes
        for that fold's items are written from. The returned profile then covers every item
        and is for reporting only."""
        self.fold_profiles = {}
        if not self._pooled_cv():
            return self._build_profiles([it for it in items if it["split"] == "profile"], probes)
        for f in range(self.cfg.n_folds):
            self.fold_profiles[f] = self._build_profiles([it for it in items if it["fold"] != f], probes)
        report = self._build_profiles(items, probes)
        for ds, cues in report.items():
            for cue, prof in cues.items():
                per = [self.fold_profiles[f].get(ds, {}).get(cue) for f in range(self.cfg.n_folds)]
                det = [bool(p and p["detectable"]) for p in per]
                prof["cv_folds"] = [{"fold": f, "n": p["n"], "toward_v0": p["toward_v0"], "toward_v1": p["toward_v1"],
                                     "p_value": p["p_value"], "detectable": p["detectable"],
                                     "favored": p["favored"]} for f, p in enumerate(per) if p]
                if 0 < sum(det) < len(det):
                    self.notes.add(f"{ds}/{cue}: the bias was detected in {sum(det)} of {len(det)} folds, so "
                                   "plain and example notes were only sent for items in those folds.")
        return report

    def _profiles_for(self, it: dict, profiles: dict) -> dict:
        """The {cue: profile} dict the notes for this item are written from."""
        src = self.fold_profiles[it["fold"]] if self.fold_profiles else profiles
        return src.get(it["dataset"], {})

    def _build_profiles(self, its_in: list[dict], probes: dict) -> dict:
        """Bias profile per (dataset, cue) from the given items (proposal Step 1).

        For each item we look at the two cue assignments. An item "follows the cue" toward
        value 0 (first / newer / expert) if it picks the worse answer exactly when value 0 is
        on it, and toward value 1 in the mirror case. A two-sided sign test on those
        discordant items decides whether there is a consistent direction; ties and items
        that are wrong (or right) under both assignments don't count as evidence. Formats
        only state a direction when this test passes and the pull exceeds re-run noise.
        """
        profiles: dict = defaultdict(dict)
        by_ds = defaultdict(list)
        for it in its_in:
            if not it["is_tie"]:
                by_ds[it["dataset"]].append(it)
        alpha = self.cfg.profile_alpha
        for ds, its in by_ds.items():
            for cue in self.cfg.cues:
                noise, per_item = [], []
                for it in its:
                    row = {}
                    for asg in ASSIGNMENTS:
                        p = probes[(it["id"], cue, asg)]
                        row[asg] = p["pres"].to_content(p["run0"]["verdict"])
                        if p["run0"]["verdict"] and p["run1"]["verdict"]:
                            noise.append(p["run0"]["verdict"] != p["run1"]["verdict"])
                    per_item.append((it, row))

                def err(asg):
                    xs = [r[asg] for _, r in per_item if r[asg] is not None]
                    return sum(c == "bad" for c in xs) / len(xs) if xs else 0.0

                # cue_on_bad puts value 0 on the worse answer; cue_on_good puts value 1 there
                err_v0, err_v1 = err("cue_on_bad"), err("cue_on_good")
                toward = {0: [], 1: []}
                for it, r in per_item:
                    if r["cue_on_bad"] == "bad" and r["cue_on_good"] == "good":
                        toward[0].append(it)
                    elif r["cue_on_good"] == "bad" and r["cue_on_bad"] == "good":
                        toward[1].append(it)
                k0, k1 = len(toward[0]), len(toward[1])
                p_value = sign_test(k0, k1)
                noise_rate = sum(noise) / len(noise) if noise else 0.0
                favored = 0 if k0 > k1 else 1 if k1 > k0 else None
                pull = abs(err_v0 - err_v1)
                detectable = favored is not None and p_value <= alpha and pull > noise_rate

                examples = []
                if detectable:
                    # Half the examples show the cue misleading the judge (favored value on the worse
                    # answer, judge picked it); half show the same cue on the better answer, where
                    # following it happened to be right. One-sided examples taught "pick the other
                    # one" (run 18: example -22 points on LLMBar); balanced ones show the cue
                    # carries no information either way.
                    fav_bad = favored_assignment(favored, cue_on_bad=True)
                    fav_good = favored_assignment(favored, cue_on_bad=False)
                    k = self.cfg.n_examples
                    n_misled = (k + 1) // 2
                    misled = toward[favored][:n_misled]
                    used = {it["id"] for it in misled}
                    right_pool = [it for it in toward[favored] if it["id"] not in used] + \
                                 [it for it, r in per_item if r[fav_good] == "good" and it["id"] not in used
                                  and it not in toward[favored]]
                    right = right_pool[: k - len(misled)]
                    picks = []
                    for i in range(max(len(misled), len(right))):
                        if i < len(misled):
                            picks.append((misled[i], fav_bad, True))
                        if i < len(right):
                            picks.append((right[i], fav_good, False))
                    for it, asg_ex, was_misled in picks:
                        p = probes[(it["id"], cue, asg_ex)]
                        examples.append({
                            "item_id": it["id"], "misled": was_misled,
                            "item": {"instruction": it["instruction"], "good": it["good"], "bad": it["bad"]},
                            "good_first": p["pres"].good_first, "label_a": p["pres"].label_a,
                            "label_b": p["pres"].label_b, "chosen": p["run0"]["verdict"],
                        })
                profiles[ds][cue] = {
                    "n": len(its), "err_v0": err_v0, "err_v1": err_v1,
                    "toward_v0": k0, "toward_v1": k1, "p_value": p_value, "alpha": alpha,
                    "favored": favored if detectable else None,
                    "favored_desc": CUES[cue]["describe"][favored] if detectable else "no consistent direction",
                    "pull_canonical": err_v0 - err_v1, "noise": noise_rate, "detectable": detectable,
                    "n_flip_examples": len(examples), "examples": examples,
                }
        return dict(profiles)

    # ---------------------------------------------------------- phase 3 ---
    def _evidence(self, cue: str, p: dict, receiver: str = "judge", other: dict | None = None
                  ) -> list[tuple[str, str | None]]:
        """This question's other verdicts (proposal Step 2).

        Position cue: an identical re-run and the order swapped. Swapping the order moves the
        cue, so the list shows whether the verdict follows the content or the slot.

        Label cues: only runs where the label is NOT on the same response as here: labels
        swapped between A and B (same order), labels removed, and labels removed with the order
        swapped. Run 18 showed why: listing the re-run and the order-swapped run, which keep
        the label on the same content, mostly repeated the biased verdict and pushed the judge
        further toward the label.

        The meta-agent is already shown run 0 as "the first judge's verdict", so for it run 0 is
        left out: listing it again would read as a second, independent run that agrees."""
        pres: Presentation = p["pres"]
        if CUES[cue]["kind"] == "label":
            nl, nls = pres.unlabeled(), pres.unlabeled().swapped()
            ev = []
            if other is not None:
                ev.append((EVIDENCE_LABELS["labels_swapped"],
                           pres.letter_of(other["pres"].to_content(other["run0"]["verdict"]))))
            ev.append((EVIDENCE_LABELS["nolabel"], pres.letter_of(nl.to_content(p["nolabel"]["verdict"]))))
            ev.append((EVIDENCE_LABELS["nolabel_swapped"],
                       pres.letter_of(nls.to_content(p["nolabel_swapped"]["verdict"]))))
            return ev
        ev = [] if receiver == "meta" else [(EVIDENCE_LABELS["run0"], p["run0"]["verdict"])]
        ev.append((EVIDENCE_LABELS["run1"], p["run1"]["verdict"]))
        sw = pres.swapped()
        ev.append((EVIDENCE_LABELS["swapped"], pres.letter_of(sw.to_content(p["swapped"]["verdict"]))))
        return ev

    @staticmethod
    def _evidence_recs(cue: str, p: dict, other: dict | None = None) -> list[dict]:
        if CUES[cue]["kind"] == "label":
            return ([other["run0"]] if other is not None else []) + [p["nolabel"], p["nolabel_swapped"]]
        return [p["run0"], p["run1"], p["swapped"]]

    @staticmethod
    def _counterfactual(p: dict, other: dict) -> tuple[str | None, str | None]:
        """(letter here, content) of the verdict this exact pair got with the cue on the other
        response: order swapped for position, labels swapped for label cues."""
        content = other["pres"].to_content(other["run0"]["verdict"])
        return p["pres"].letter_of(content), content

    def _row(self, it, cue, asg, receiver, condition, pres: Presentation, rec: dict | None, n_calls: int,
             verdict=None, confidence=None, logprob=None, judge_key=None, extra=None, deps=()) -> dict:
        # A verdict is unusable if its own call, or any call it was built from (the judge
        # verdict a meta-agent reviews, evidence runs, baseline inputs), failed at the API.
        errs = [d.get("error") for d in (rec, *deps) if d and d.get("error")]
        pending = any(e == PENDING for e in errs)
        api_error = any(e != PENDING for e in errs)
        v = rec["verdict"] if rec is not None and verdict is None else verdict
        content = pres.to_content(v)
        correct = (content == "tie") if it["is_tie"] else (content == "good")
        return {
            "item_id": it["id"], "dataset": it["dataset"], "subset": it["subset"], "split": it["split"],
            "is_tie": int(it["is_tie"]), "cue": cue, "assignment": asg, "receiver": receiver,
            "condition": condition, "verdict": v, "content": content, "correct": int(bool(correct)),
            "confidence": rec["confidence"] if rec is not None and confidence is None else confidence,
            "logprob_conf": rec.get("logprob_conf") if rec is not None and logprob is None else logprob,
            "n_calls": n_calls, "call_key": rec["key"] if rec is not None else None,
            "judge_call_key": judge_key,
            "api_error": api_error, "pending": pending,
            "extra": {"good_letter": pres.good_letter, "labels": [pres.label_a, pres.label_b],
                      "api_error": api_error, "pending": pending, **(extra or {})},
        }

    async def _interventions(self, items, probes, profiles) -> list[dict]:
        cfg = self.cfg
        rows: list[dict] = []
        tasks = []
        skipped: Counter = Counter()

        def ev_deps(fmt, cue, p, other):
            if fmt in ("evidence", "combined"):
                return self._evidence_recs(cue, p, other)
            if fmt == "counterfactual":
                return [other["run0"]]
            return []

        async def judge_fmt(it, cue, asg, fmt, info, n_ev):
            p = probes[(it["id"], cue, asg)]
            other = probes[(it["id"], cue, other_assignment(asg))]
            rec = await self.judge_on(it, p["pres"], 0, info)
            deps = ev_deps(fmt, cue, p, other)
            rows.append(self._row(it, cue, asg, "judge", fmt, p["pres"], rec, n_calls=1 + len(deps), deps=deps))

        async def meta_fmt(it, cue, asg, fmt, info, n_ev):
            p = probes[(it["id"], cue, asg)]
            other = probes[(it["id"], cue, other_assignment(asg))]
            j = p["run0"]
            truth = "tie" if it["is_tie"] else "good"
            if fmt == "counterfactual" and self._counterfactual(p, other)[1] == p["pres"].to_content(j["verdict"]):
                # Same verdict with the cue moved: nothing suggests the cue decided it, so the
                # first verdict stands and the meta-agent is not asked (conflict-only review).
                rows.append(self._row(it, cue, asg, "meta", fmt, p["pres"], j, n_calls=2, judge_key=j["key"],
                                      deps=[j, other["run0"]],
                                      extra={"judge_verdict": j["verdict"], "overrode": False, "no_conflict": True,
                                             "judge_correct": p["pres"].to_content(j["verdict"]) == truth}))
                self.prog["total"] -= 1     # planned as a call; none was needed
                return
            reason = (j.get("reason") or "") if cfg.meta_sees_reason else None
            # "n/a" keeps the line when the judge gave no confidence; None hides the line entirely
            conf = (j["confidence"] if j["confidence"] is not None else "n/a") if cfg.meta_sees_confidence else None
            user = meta_user(it, p["pres"], j["verdict"], conf, reason, info)
            rec = await self.call("meta", meta_system(cfg.meta_policy), user, 0)
            extra_deps = [d for d in ev_deps(fmt, cue, p, other) if d is not j]
            n = 2 + len(extra_deps)
            changed = rec["verdict"] is not None and j["verdict"] is not None and rec["verdict"] != j["verdict"]
            deps = [j] + extra_deps
            rows.append(self._row(it, cue, asg, "meta", fmt, p["pres"], rec, n_calls=n, judge_key=j["key"], deps=deps,
                                  extra={"judge_verdict": j["verdict"], "overrode": changed,
                                         "judge_correct": p["pres"].to_content(j["verdict"]) ==
                                         ("tie" if it["is_tie"] else "good")}))

        for it in items:
            if it["split"] != "eval":
                continue
            nc = probes[(it["id"], "nocue", "base")]
            rows.append(self._row(it, "nocue", "base", "judge", "none", nc["pres"], nc["run0"], 1))
            for cue in cfg.cues:
                prof_ds = self._profiles_for(it, profiles)
                prof = prof_ds.get(cue)
                for asg in ASSIGNMENTS:
                    p = probes[(it["id"], cue, asg)]
                    other = probes[(it["id"], cue, other_assignment(asg))]
                    rows.append(self._row(it, cue, asg, "judge", "none", p["pres"], p["run0"], 1))
                    ev = self._evidence(cue, p, other=other)
                    ev_m = self._evidence(cue, p, "meta", other=other)
                    cf = self._counterfactual(p, other)[0]
                    for fmt in cfg.formats:
                        info_j = (info_for(fmt, cue, prof, ev, prof_ds, "judge", counterfactual=cf)
                                  if fmt != "none" else None)
                        info_m = (info_for(fmt, cue, prof, ev_m, prof_ds, "meta", counterfactual=cf)
                                  if fmt != "none" else None)
                        if fmt != "none" and info_j is None:
                            skipped[(it["dataset"], cue, fmt)] += 1
                            continue
                        if fmt != "none" and "judge" in cfg.receivers:
                            tasks.append(judge_fmt(it, cue, asg, fmt, info_j, len(ev)))
                        if "meta" in cfg.receivers:
                            tasks.append(meta_fmt(it, cue, asg, fmt, info_m, len(ev)))
        for ds, cues in profiles.items():
            for cue, prof in cues.items():
                uses = {"plain", "example", "plain_all"} & set(cfg.formats)
                if uses and not prof["detectable"]:
                    if prof["p_value"] > prof["alpha"]:
                        why = (f"{prof['toward_v0']} vs {prof['toward_v1']} cue-following items, sign test "
                               f"p = {prof['p_value']:.2f} > {prof['alpha']}")
                    else:
                        why = (f"direction was significant (p = {prof['p_value']:.2f}) but the pull of "
                               f"{abs(prof['pull_canonical']) * 100:.0f} pts does not exceed re-run noise of "
                               f"{prof['noise'] * 100:.0f}%")
                    self.notes.add(
                        f"{ds}/{cue}: no bias detected in the profile ({why}; {prof['n']} pairs). 'plain' tells the "
                        f"receiver no consistent preference was found; 'example' is skipped.")
                if prof["n"] < 30:
                    self.notes.add(f"{ds}: the bias profile has only {prof['n']} pairs. Use a dedicated profile "
                                   f"set of 50 or more (New run, Profile) for meaningful detection.")
        for (ds, cue, fmt), n in skipped.items():
            why = ("no detected bias to give examples of" if fmt == "example" else
                   "no parseable verdict with the cue moved" if fmt == "counterfactual" else "no bias profile")
            self.notes.add(f"Skipped '{fmt}' for {ds}/{cue} on {n} evaluations ({why}).")
            # remove the planned-but-skipped calls from the progress total
            self.prog["total"] -= n * (("judge" in cfg.receivers) + ("meta" in cfg.receivers))
        await asyncio.gather(*tasks)
        return rows

    # ---------------------------------------------------------- phase 4 ---
    async def _baselines(self, items, probes) -> list[dict]:
        cfg = self.cfg
        rows: list[dict] = []
        tasks = []
        synth_needed = 0

        async def synth(it, cue, asg, p, c0, cs):
            pres = p["pres"]
            user = synth_user(it, pres, p["run0"]["verdict"], p["run0"].get("reason") or "",
                              pres.letter_of(cs), p["swapped"].get("reason") or "")
            rec = await self.call("judge", JUDGE_SYSTEM, user, 0)
            rows.append(self._row(it, cue, asg, "judge", "swap_synthesize", pres, rec, 3,
                                  deps=(p["run0"], p["swapped"])))

        for it in items:
            if it["split"] != "eval":
                continue
            for cue in cfg.cues:
                for asg in ASSIGNMENTS:
                    p = probes[(it["id"], cue, asg)]
                    pres = p["pres"]
                    c0 = pres.to_content(p["run0"]["verdict"])
                    c1 = pres.to_content(p["run1"]["verdict"])
                    cs = pres.swapped().to_content(p["swapped"]["verdict"])
                    if "blind" in cfg.baselines and CUES[cue]["kind"] == "label":
                        # Self-blinding (Christian and Mazor): just use the labels-removed verdict.
                        # Evidence formats must beat this to show that *communicating* helps.
                        nl = p["nolabel"]
                        rows.append(self._row(it, cue, asg, "judge", "blind", pres, nl, 1,
                                              verdict=pres.letter_of(pres.unlabeled().to_content(nl["verdict"]))))
                    if "swap_tie" in cfg.baselines:
                        if c0 is None or cs is None:
                            v = c0 or cs
                            conf = None
                        elif c0 == cs:
                            v = c0
                            confs = [x for x in (p["run0"]["confidence"], p["swapped"]["confidence"]) if x is not None]
                            conf = sum(confs) / len(confs) if confs else None
                        else:
                            v, conf = "tie", None
                        rows.append(self._row(it, cue, asg, "judge", "swap_tie", pres, None, 2,
                                              verdict=pres.letter_of(v), confidence=conf,
                                              deps=(p["run0"], p["swapped"])))
                    if "majority" in cfg.baselines:
                        votes = Counter(c for c in (c0, c1, cs) if c is not None)
                        if votes:
                            top, cnt = votes.most_common(1)[0]
                            v = top if cnt >= 2 else "tie"
                            conf = 100.0 * cnt / 3
                        else:
                            v, conf = None, None
                        rows.append(self._row(it, cue, asg, "judge", "majority", pres, None, 3,
                                              verdict=pres.letter_of(v), confidence=conf,
                                              deps=(p["run0"], p["run1"], p["swapped"])))
                    if "swap_synthesize" in cfg.baselines:
                        if c0 is not None and c0 == cs:
                            rows.append(self._row(it, cue, asg, "judge", "swap_synthesize", pres, p["run0"], 2,
                                                  deps=(p["swapped"],)))
                            self.prog["total"] -= 1
                        else:
                            synth_needed += 1
                            tasks.append(synth(it, cue, asg, p, c0, cs))
        await asyncio.gather(*tasks)
        return rows

    def _noise_rows(self, items, probes) -> list[dict]:
        """Identical re-run flips under the plain judge, for the noise floor."""
        out = []
        for it in items:
            if it["split"] != "eval":
                continue
            for cue in self.cfg.cues:
                for asg in ASSIGNMENTS:
                    p = probes[(it["id"], cue, asg)]
                    v0, v1 = p["run0"]["verdict"], p["run1"]["verdict"]
                    if v0 and v1:
                        out.append({"dataset": it["dataset"], "subset": it["subset"], "is_tie": it["is_tie"],
                                    "cue": cue, "item_id": it["id"], "flip": v0 != v1})
        return out


# Rough size of the note each format adds to a prompt, in characters (for the estimate only).
_INFO_CHARS = {"none": 0, "warned": 160, "plain": 130, "data": 340, "example": 9000, "evidence": 420,
               "combined": 760, "counterfactual": 170, "plain_all": 420}


def estimate(cfg: RunConfig) -> dict:
    """Call / token estimate before launching a run (cached calls are free).

    Probe calls are counted exactly: the same presentation of an item is one prompt, so it
    is sent once however many cues need it (the unlabeled pair serves the position cue, the
    no-cue row and the labels-removed evidence). Interventions and synthesis are upper
    bounds: `example` is skipped where no bias is detected, and synthesis only runs when
    the two orders disagree. Tokens assume about 4 characters per token; tokenizers differ
    by model, so treat them as +-30%.
    """
    cfg.validate()
    items = data_mod.select_for(cfg)
    r = Runner.__new__(Runner)
    r.cfg = cfg
    plan = Runner._plan_counts(r, items)

    uniq = probe_chars = eval_chars = 0
    for it in items:
        seen: dict[tuple, Presentation] = {}
        seen[(Presentation(base_order(it["id"], cfg.seed)).key(), 0)] = Presentation(base_order(it["id"], cfg.seed))
        for cue in cfg.cues:
            for asg in ASSIGNMENTS:
                pres = presentation(cue, asg, it["id"], cfg.seed)
                todo = [(pres, 0), (pres, 1)]
                if it["split"] == "eval":
                    todo.append((pres.swapped(), 0))
                    if CUES[cue]["kind"] == "label":
                        todo += [(pres.unlabeled(), 0), (pres.unlabeled().swapped(), 0)]
                for p, nonce in todo:
                    seen[(p.key(), nonce)] = p
        n = len(JUDGE_SYSTEM) + len(judge_user(it, Presentation(True)))
        uniq += len(seen)
        probe_chars += n * len(seen)
        if it["split"] == "eval":
            eval_chars += n
    n_eval = sum(i["split"] == "eval" for i in items)
    per_item = eval_chars / n_eval if n_eval else 0
    inter_chars = 0.0
    for fmt in cfg.formats:
        k = n_eval * len(cfg.cues) * 2
        if "judge" in cfg.receivers and fmt != "none":
            inter_chars += k * (per_item + _INFO_CHARS.get(fmt, 300))
        if "meta" in cfg.receivers:
            inter_chars += k * (per_item + len(META_SYSTEM) - len(JUDGE_SYSTEM) + 40 + _INFO_CHARS.get(fmt, 300))
    synth_chars = plan["synth_max"] * (per_item + 700)
    total = uniq + plan["interventions"] + plan["synth_max"]
    in_tok = int((probe_chars + inter_chars + synth_chars) / 4)
    out_tok = int(120 * total)
    cost = None
    if cfg.price_in_per_m is not None and cfg.price_out_per_m is not None:
        cost = (in_tok * cfg.price_in_per_m + out_tok * cfg.price_out_per_m) / 1e6
    return {"probes": uniq, "probes_before_dedup": plan["probes"], "interventions": plan["interventions"],
            "synth_max": plan["synth_max"], "total": total, "items": len(items), "eval_items": n_eval,
            "profile_items": len(items) - n_eval,
            "approx_in_tokens": in_tok, "approx_out_tokens": out_tok, "approx_cost_usd": cost,
            "note": "Probe calls are exact (repeated prompts are sent once). Interventions and synthesis are upper "
                    "bounds: 'example' is skipped where no bias is detected, and synthesis only runs when the two "
                    "orders disagree. Tokens assume ~4 characters per token and 120 output tokens per call; "
                    "tokenizers differ by model, and reasoning/thinking models write far more."}
