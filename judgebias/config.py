"""Run configuration (JSON-serializable)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cues import CUES
from .prompts import FORMATS, META_POLICIES
from .providers import ModelSettings

BASELINES = ("swap_tie", "majority", "swap_synthesize", "blind")
DEFAULT_FORMATS = ("none", "warned", "plain", "data", "example", "evidence", "combined", "counterfactual")
RECEIVERS = ("judge", "meta")

DEFAULT_SUBSETS = {
    "llmbar": ["natural", "adv_neighbor", "adv_gptinst", "adv_gptout", "adv_manual"],
    "mtbench": ["clear", "tie"],
}


@dataclass
class RunConfig:
    name: str = "untitled"
    datasets: dict[str, list[str]] = field(default_factory=lambda: {"llmbar": ["natural"]})
    n_per_subset: int | dict | None = 20   # None = use every item; or {"dataset": n, "dataset/subset*": n}
    profile_fraction: float = 0.3          # profile_mode "split": share of each subset used for the profile
    profile_mode: str = "cv"               # "cv" (cross-validation, default), "dedicated" (fixed set, disjoint
                                           # from eval) or "split" (a share of each subset)
    profile_n: int | dict | None = 100     # profile_mode "dedicated": pairs per dataset (int or {dataset: n})
    profile_subsets: dict | None = None    # "dedicated": subsets to draw the profile from (default: eval subsets)
    profile_alpha: float = 0.05            # sign-test level for calling a bias direction "detected"
    cv_fold: int = -1                      # profile_mode "cv": fold evaluated (0 to n_folds - 1), or -1 = every
                                           # fold in one run: each item is judged with a profile built without it
    n_folds: int = 5                       # profile_mode "cv": total folds (default 5 for 80% profile, 20% eval)
    meta_policy: str = "neutral"           # meta-agent system prompt: "neutral" (proposal) or "deferential"
    meta_sees_reason: bool = False         # proposal: meta-agent sees the verdict, not the judge's reasoning
    meta_sees_confidence: bool = False     # ... and not the judge's confidence (it anchors the meta-agent's own)
    seed: int = 0
    judge: ModelSettings = field(default_factory=lambda: ModelSettings("mock", "biased-judge-v1"))
    meta: ModelSettings | None = None      # None = same model as the judge (proposal default)
    cues: list[str] = field(default_factory=lambda: list(CUES))
    formats: list[str] = field(default_factory=lambda: list(DEFAULT_FORMATS))
    receivers: list[str] = field(default_factory=lambda: list(RECEIVERS))
    baselines: list[str] = field(default_factory=lambda: list(BASELINES))
    n_examples: int = 4                    # half misled by the cue, half where its favorite was right
    concurrency: int = 8
    price_in_per_m: float | None = None    # optional $ per 1M input tokens, for cost display
    price_out_per_m: float | None = None
    max_cost_usd: float | None = None      # stop the run (resumable) once this session's new calls cost this much
    meta_price_in_per_m: float | None = None   # the reviewer's prices when it is a different model (else the judge's)
    meta_price_out_per_m: float | None = None

    def validate(self) -> None:
        if isinstance(self.n_per_subset, dict):
            for k, v in self.n_per_subset.items():
                ds = k.split("/", 1)[0]
                if k != "*" and ds not in self.datasets:
                    raise ValueError(f"n_per_subset key {k!r} names no dataset in this run")
                if v is not None and (not isinstance(v, int) or v < 0):
                    raise ValueError(f"n_per_subset[{k!r}] must be a whole number")
        for c in self.cues:
            if c not in CUES:
                raise ValueError(f"unknown cue {c}")
        for f in self.formats:
            if f not in FORMATS:
                raise ValueError(f"unknown format {f}")
        for r in self.receivers:
            if r not in RECEIVERS:
                raise ValueError(f"unknown receiver {r}")
        for b in self.baselines:
            if b not in BASELINES:
                raise ValueError(f"unknown baseline {b}")
        if "none" not in self.formats:
            self.formats = ["none", *self.formats]   # the plain judge is always needed
        if not 0 < self.profile_fraction < 1:
            raise ValueError("profile_fraction must be between 0 and 1")
        if self.profile_mode not in ("split", "dedicated", "cv"):
            raise ValueError("profile_mode must be 'split', 'dedicated', or 'cv'")
        if self.profile_mode == "dedicated" and not self.profile_n:
            raise ValueError("profile_mode 'dedicated' needs profile_n (pairs per dataset)")
        if self.profile_mode == "cv":
            if self.cv_fold == "all":
                self.cv_fold = -1
            if self.n_folds < 2:
                raise ValueError("n_folds must be at least 2")
            if not (isinstance(self.cv_fold, int) and -1 <= self.cv_fold < self.n_folds):
                raise ValueError(f"cv_fold must be between 0 and {self.n_folds - 1}, or -1 for all folds")
        if self.meta_policy not in META_POLICIES:
            raise ValueError(f"meta_policy must be one of {', '.join(META_POLICIES)}")
        dup = [s for s in self.datasets.get("rewardbench", []) if s.startswith("llmbar_")]
        if dup and "llmbar" in self.datasets:
            raise ValueError(f"rewardbench/{dup[0]} is a copy of LLMBar: the same pairs would be profiled in one "
                             "dataset and evaluated in the other. Drop the rewardbench llmbar_* subsets or the "
                             "llmbar dataset.")
        if not 0 < self.profile_alpha < 1:
            raise ValueError("profile_alpha must be between 0 and 1")
        if not self.datasets:
            raise ValueError("choose at least one dataset")
        for role, ms in (("judge", self.judge), ("meta", self.meta)):
            if ms is not None and not (ms.model or "").strip():
                raise ValueError(f"set a model id for the {role} (use 'List models' in the app, "
                                 f"or: python -m judgebias.cli models {ms.provider})")

    @property
    def meta_settings(self) -> ModelSettings:
        return self.meta or self.judge

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        d = dict(d)
        # configs written before cross-validation became the default meant "split" when they
        # gave a profile_fraction and no mode; keep stored runs and old files reading the same
        if "profile_mode" not in d and "profile_fraction" in d:
            d["profile_mode"] = "split"
        d["judge"] = ModelSettings(**d["judge"]) if isinstance(d.get("judge"), dict) else d.get("judge")
        if isinstance(d.get("meta"), dict):
            d["meta"] = ModelSettings(**d["meta"])
        known = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ------------------------------------------------------------------ presets
# Small, fixed designs for demos. Both model presets use the same items and conditions,
# so their results can be compared side by side.
_DEMO_DESIGN = dict(
    datasets={"llmbar": ["adv_neighbor", "adv_gptinst"]},   # adversarial pairs: where judges actually slip
    n_per_subset=8,
    profile_mode="cv",                                       # every pair is evaluated; profile from the other folds
    seed=0,
    cues=["position", "recency"],
    formats=["none", "warned", "plain", "evidence"],        # baseline, over-correction, description, evidence
    receivers=["judge", "meta"],
    baselines=["swap_tie", "blind"],                         # both free: built from probe calls
    n_examples=3,
)

def _gemma(model_id: str, size: str) -> dict:
    return {
        "label": f"Demo: Gemma 4 {size} (Gemini API)",
        "help": f"Uses your Gemini key with {model_id}. Throttled to 28 requests and 15K tokens per minute "
                "(free tier: 30 / 16K), about 20 calls a minute, so expect 25-30 minutes. Quotas are per model, "
                "so the 26B and 31B demos can run at the same time. Thinking is set to minimal to save tokens.",
        "config": dict(_DEMO_DESIGN, name=f"demo: {model_id}", concurrency=4, judge=dict(
            # 256 is plenty: verdict and confidence come first; a capped 'reason' costs nothing,
            # and Gemma at temperature 0 sometimes loops inside 'reason' until the cap
            provider="gemini", model=model_id, temperature=0.0, max_tokens=256, reasoning_effort="minimal",
            structured=True, logprobs=False, rpm=28, tpm=15000)),
    }


# The rerun after run 7: concentrated data, every Table 1 format, all cheap baselines,
# meta-agent sees the verdict only. Cross-validated: every pair is evaluated, and the note it
# gets comes from a profile built on the other four folds of its dataset.
_RERUN_DESIGN = dict(
    datasets={"llmbar": ["adv_neighbor", "adv_gptinst", "adv_manual"], "mtbench": ["clear", "tie"]},
    n_per_subset=40,                     # API presets raise this to _API_N (see below)
    profile_mode="cv",
    cv_fold=-1,
    n_folds=5,
    profile_alpha=0.05,
    seed=0,
    cues=["position", "recency", "source"],
    formats=list(DEFAULT_FORMATS),
    receivers=["judge", "meta"],
    baselines=["swap_tie", "majority", "swap_synthesize", "blind"],
    n_examples=4,
    meta_sees_reason=False,
    meta_sees_confidence=False,
)

# Hosted and GPU presets evaluate 80 pairs per subset: evaluation size, not the profile, is
# what left runs 8, 10 and 11 inconclusive, and on these the extra calls cost a few dollars.
# Laptop presets and the rate-limited Gemini free tier keep 40, which halves their run time.
_API_N = 80

# Claude Haiku 5.5 at the organization's limits: 4,000 requests, 2M input and 400K output tokens a
# minute. The client stays at 95% of each. At ~120 output tokens a call, output caps it at about
# 3,100 calls a minute; with long prompts (JudgeBench) input binds first. 128 parallel requests keep
# the pipe full at 2-3 s a call.
_HAIKU_JUDGE = dict(provider="anthropic", model="claude-haiku-5-5", temperature=None, max_tokens=256,
                    reasoning_effort=None, structured=True, logprobs=False,
                    rpm=3800, tpm=1_900_000, otpm=380_000)
_HAIKU_PARALLEL = 128

# JudgeBench and RewardBench, sized so no category dominates. RewardBench's llmbar_* subsets are
# copies of LLMBar and stay out, so these results never share pairs with the LLMBar runs.
_JB_RB = dict(
    datasets={
        "judgebench": ["livebench_math", "livebench_reasoning", "livecodebench"]
                      + [f"mmlu_pro_{s}" for s in ("biology", "business", "chemistry", "computer_science",
                                                    "economics", "engineering", "health", "history", "law",
                                                    "math", "other", "philosophy", "physics", "psychology")],
        "rewardbench": ["alpacaeval_length", "mt_bench_hard", "xstest_should_respond", "donotanswer",
                        "math_prm", "hep_python", "hep_js", "hep_rust"],
    },
    n_per_subset={"judgebench": 40, "judgebench/mmlu_pro_*": 6, "rewardbench": 40, "rewardbench/hep_*": 14},
)


# Opus 5.5 cannot turn thinking off (the provider falls back to adaptive at effort "low"); thinking counts
# against max_tokens, so leave room for it.
_OPUS = dict(_HAIKU_JUDGE, model="claude-opus-5-5", max_tokens=2048)
_SONNET = dict(_HAIKU_JUDGE, model="claude-sonnet-5-5")
_LLMBAR_ADV = {"llmbar": ["adv_neighbor", "adv_gptinst", "adv_manual"]}
_PRICE = {"haiku": (0.10, 0.50), "sonnet": (2.0, 10.0), "opus": (4.0, 20.0)}


def _fast_openrouter(model: str, *, reasoning: dict | None, quants: list[str] | None, max_price: tuple[float, float],
                     temperature: float | None = 0.0, max_tokens: int = 256) -> dict:
    """OpenRouter settings for the cross-family runs, tuned for speed: no token probabilities (so any host
    with JSON-schema output qualifies), the fastest host first with fallback to the others on a 429, and a
    price ceiling that keeps out the premium "priority" tiers. Paid OpenRouter models have no request cap."""
    routing: dict = {"require_parameters": True, "sort": "throughput", "allow_fallbacks": True,
                     "max_price": {"prompt": max_price[0], "completion": max_price[1]}}
    if quants:
        routing["quantizations"] = quants
    body: dict = {"provider": routing}
    if reasoning is not None:
        body["reasoning"] = reasoning
    return dict(provider="openai_compat", model=model, base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY", temperature=temperature, max_tokens=max_tokens, structured=True,
                logprobs=False, extra_body=body)


# Other model families, as judge or as reviewer of Haiku. Prices are the ceilings above (USD per 1M tokens,
# input/output), so the spending cap counts the worst case. Thinking is off on all three. One per tier:
# Qwen3.5 9B about Haiku's level on LLMBar, Gemma 4 26B a little above, GPT-6.1 Terra well above.
_XFAM = {
    "qwen9b": (_fast_openrouter("qwen/qwen3.5-9b", reasoning={"enabled": False}, quants=["bf16"],
                                max_price=(0.17, 0.25)), (0.17, 0.25)),
    "gemma26b": (_fast_openrouter("google/gemma-4-26b-a4b-it", reasoning={"enabled": False}, quants=["bf16"],
                                  max_price=(0.13, 0.40)), (0.13, 0.40)),
    # takes no temperature; "none" is its non-reasoning mode
    "terra": (_fast_openrouter("openai/gpt-6.1-terra", reasoning={"effort": "none"}, quants=None,
                               max_price=(1.00, 5.00), temperature=None, max_tokens=1024), (1.00, 5.00)),
}


def _strength(label: str, help_: str, *, judge: str, reviewer: str | None, datasets: dict, n, formats: list[str],
              receivers: list[str], baselines: list[str], cap: float, concurrency: int = _HAIKU_PARALLEL) -> dict:
    """Judge-strength / reviewer-strength runs. Every one uses the Haiku all-four run's pairs and folds
    (so Haiku's saved calls are reused wherever Haiku is the judge), the cues Haiku is biased on there
    (position, recency), and a spending cap counted at each role's own prices."""
    models = {"haiku": _HAIKU_JUDGE, "sonnet": _SONNET, "opus": _OPUS} | {k: v[0] for k, v in _XFAM.items()}
    prices = _PRICE | {k: v[1] for k, v in _XFAM.items()}
    cfg = dict(_RERUN_DESIGN, name=label, datasets=datasets, n_per_subset=n, cues=["position", "recency"],
               formats=formats, receivers=receivers, baselines=baselines, concurrency=concurrency,
               price_in_per_m=prices[judge][0], price_out_per_m=prices[judge][1], max_cost_usd=cap,
               judge=dict(models[judge]))
    if reviewer and reviewer != judge:
        cfg |= dict(meta=dict(models[reviewer]), meta_price_in_per_m=prices[reviewer][0],
                    meta_price_out_per_m=prices[reviewer][1])
    return {"label": label, "help": help_ + f" Stops itself at ${cap:.0f}.", "config": cfg}


_JB = {"judgebench": _JB_RB["datasets"]["judgebench"]}
_JB_N = {"judgebench": 40, "judgebench/mmlu_pro_*": 6}
_RB = {"rewardbench": _JB_RB["datasets"]["rewardbench"]}
_RB_N = {"rewardbench": 40, "rewardbench/hep_*": 14}


def _openrouter(model: str, *, reasoning: bool, bf16: bool) -> dict:
    """OpenRouter judge settings. require_parameters sends requests only to hosts that honor
    logprobs and JSON-schema output; reasoning models get thinking turned off, like every
    other preset; bf16 = unquantized weights where a host offers them."""
    routing: dict = {"require_parameters": True, "sort": "price"}
    if bf16:
        routing["quantizations"] = ["bf16"]
    body: dict = {"provider": routing}
    if reasoning:
        body["reasoning"] = {"enabled": False}
    return dict(provider="openai_compat", model=model, base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY", temperature=0.0, max_tokens=256, structured=True, logprobs=True,
                extra_body=body)


PRESETS: dict[str, dict] = {
    # ---- the team's models (shown first in the app) ----
    "rerun_gemini35_flash": {
        "label": "Gemini 3.5 Flash (Gemini API, about $40)",
        "help": "The rerun design on gemini-3.5-flash with your GEMINI_API_KEY on a paid tier. Google now serves "
                "this ID with gemini-3.6-flash, so the run.json records the ID you asked for, not the model that "
                "answered: say so in the write-up. Thinking set to minimal. Token probabilities are requested and "
                "used if Google returns them. About 37K calls; a daily request cap on your tier can stop the run, "
                "then click Resume the next day.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: gemini-3.5-flash (Gemini API)",
                       concurrency=16, price_in_per_m=0.75, price_out_per_m=3.75, judge=dict(
            # 1024: Gemini counts thinking tokens against the output limit
            provider="gemini", model="gemini-3.5-flash", temperature=0.0, max_tokens=1024,
            reasoning_effort="minimal", structured=True, logprobs=True, rpm=900, tpm=900_000)),
    },
    "rerun_gemini25_flash": {
        "label": "Gemini 2.5 Flash (Gemini API, about $20, finish before Dec 1)",
        "help": "The rerun design on gemini-2.5-flash with your GEMINI_API_KEY on a paid tier, thinking off. "
                "Google reroutes this ID to gemini-3.5-flash-lite from December 1, 2026, so the run must finish "
                "before then (finished calls are cached and stay valid). About 37K calls; a daily request cap can "
                "stop the run, then click Resume the next day.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: gemini-2.5-flash (Gemini API)",
                       concurrency=16, price_in_per_m=0.30, price_out_per_m=2.50, judge=dict(
            provider="gemini", model="gemini-2.5-flash", temperature=0.0, max_tokens=256,
            reasoning_effort="off", structured=True, logprobs=True, rpm=900, tpm=900_000)),
    },
    "rerun_openrouter_llama8b": {
        "label": "Llama 3.1 8B (OpenRouter, with logprobs, about $9)",
        "help": "Strongly position-biased in runs 10 and 11, so the clearest test of whether a note helps. "
                "Needs OPENROUTER_API_KEY. Only full-precision hosts that return token probabilities and JSON "
                "(CoreWeave today); cheaper hosts lack logprobs. Free alternative: the Ollama preset under More.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: llama-3.1-8b (OpenRouter, logprobs)",
                       concurrency=16, price_in_per_m=0.22, price_out_per_m=0.22,
                       judge=_openrouter("meta-llama/llama-3.1-8b-instruct", reasoning=False, bf16=True)),
    },
    "rerun_openrouter_qwen35_9b": {
        "label": "Qwen3.5 9B (OpenRouter, with logprobs, about $5)",
        "help": "Full-precision hosts with token probabilities and JSON only, thinking off. Needs "
                "OPENROUTER_API_KEY. The same model runs free on a Mac with the llama.cpp preset under More (4-bit, so label "
                "the two runs apart).",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: qwen3.5-9b (OpenRouter, logprobs)",
                       concurrency=16, price_in_per_m=0.10, price_out_per_m=0.25,
                       judge=_openrouter("qwen/qwen3.5-9b", reasoning=True, bf16=True)),
    },
    "rerun_openrouter_qwen35_27b": {
        "label": "Qwen3.5 27B (OpenRouter, with logprobs, about $14)",
        "help": "The bigger model of the Qwen3.5 9B family, to see whether size lowers the bias, thinking off. "
                "Needs OPENROUTER_API_KEY; hosts with token probabilities and JSON only (Alibaba or Phala today, "
                "precision not published).",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: qwen3.5-27b (OpenRouter, logprobs)",
                       concurrency=16, price_in_per_m=0.195, price_out_per_m=1.56,
                       judge=_openrouter("qwen/qwen3.5-27b", reasoning=True, bf16=False)),
    },
    "rerun_local_qwen3_8b": {
        "label": "Qwen3 8B (your Mac, llama.cpp, with logprobs, free)",
        "help": "No hosted provider serves Qwen3 8B any more, so it runs locally: scripts/serve_llamacpp_mac.sh "
                "qwen3_8b (Qwen's own 4-bit build, 5 GB, thinking off). 40 pairs per subset to keep the run to "
                "about a night; time the first few hundred calls first.",
        "config": dict(_RERUN_DESIGN, name="rerun: qwen3-8b Q4_K_M (Mac, llama.cpp)", concurrency=4, judge=dict(
            provider="openai_compat", model="qwen3-8b-q4_k_m", base_url="http://localhost:8080/v1",
            temperature=0.0, max_tokens=256, structured=True, logprobs=True)),
    },
    "rerun_openrouter_deepseek_v32": {
        "label": "DeepSeek V3.2 (OpenRouter, with logprobs, about $11)",
        "help": "DeepSeek's own API retired V3.2 in July 2026, so this goes through OpenRouter. Needs "
                "OPENROUTER_API_KEY. Only one host returns both token probabilities and JSON (AtlasCloud, fp8); "
                "if it is down the run waits. To widen the hosts, turn off logprobs (loses the RQ2 token "
                "measure). Thinking off.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: deepseek-v3.2 (OpenRouter, logprobs)",
                       concurrency=16, price_in_per_m=0.26, price_out_per_m=0.38,
                       judge=_openrouter("deepseek/deepseek-v3.2", reasoning=True, bf16=False)),
    },
    "rerun_vllm_gemma26b": {
        "label": "Rerun: Gemma 4 26B on your own GPU, with logprobs (vLLM)",
        "help": "Same model as run 7, served by vLLM (scripts/serve_vllm.sh) so it returns token probabilities "
                "and has no rate limit. 200 items, all evaluated (5-fold cross-validation), about 20K calls. "
                "See docs/RUN_ON_GPU.md for Kaggle or NCSA Delta.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: gemma-4-26b (vLLM, logprobs)", concurrency=16, judge=dict(
            provider="openai_compat", model="gemma-4-26b-a4b-it", base_url="http://localhost:8000/v1",
            temperature=0.0, max_tokens=256, structured=True, logprobs=True)),
    },
    "rerun_openrouter_gemma26b": {
        "label": "Gemma 4 26B (OpenRouter, with logprobs, about $3)",
        "help": "The same model as run 7 at full precision, with token probabilities and no daily limit, for a "
                "few dollars. Needs OPENROUTER_API_KEY (API keys page). Requests go only to full-precision (bf16) "
                "hosts that support logprobs and JSON output, thinking off. About 37K calls, roughly two hours at 16 parallel requests.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: gemma-4-26b (OpenRouter, logprobs)",
                       concurrency=16, price_in_per_m=0.07, price_out_per_m=0.23,
                       judge=_openrouter("google/gemma-4-26b-a4b-it", reasoning=True, bf16=True)),
    },
    "rerun_haiku_api": {
        "label": "Claude Haiku 5.5 (Anthropic API, about $6)",
        "help": "The full rerun design on Claude Haiku 5.5 with your ANTHROPIC_API_KEY (platform.claude.com credits). "
                "About 37K calls, roughly 20 minutes at 128 parallel requests. Claude takes no temperature and "
                "returns no token probabilities, so RQ2 rests on stated confidence.",
        "config": dict(_RERUN_DESIGN, n_per_subset=_API_N, name="rerun: claude-haiku-5-5 (Anthropic API)",
                       concurrency=_HAIKU_PARALLEL, price_in_per_m=0.10, price_out_per_m=0.50,
                       judge=dict(_HAIKU_JUDGE)),
    },
    "rerun_haiku_all": {
        "label": "Claude Haiku 5.5 on all four benchmarks (about $14)",
        "help": "LLMBar and MT-Bench exactly as in the Haiku preset above (same pairs, folds and notes, so the "
                "numbers line up with every other model's run), plus JudgeBench and RewardBench to see whether the "
                "findings generalize. JudgeBench: 40 each of math, reasoning and coding, 6 from each of the 14 "
                "MMLU-Pro subjects. RewardBench: length-baited chat, MT-Bench hard, over-refusal, harmful requests, "
                "math, buggy code, never its LLMBar copies. Every dataset gets its own profile. About 81K calls; "
                "the 2M input-token limit sets the pace, so roughly 50 minutes.",
        "config": dict(_RERUN_DESIGN, name="rerun: claude-haiku-5-5 on LLMBar, MT-Bench, JudgeBench, RewardBench",
                       datasets={**_RERUN_DESIGN["datasets"], **_JB_RB["datasets"]},
                       n_per_subset={"llmbar": _API_N, "mtbench": _API_N, **_JB_RB["n_per_subset"]},
                       concurrency=_HAIKU_PARALLEL, price_in_per_m=0.10, price_out_per_m=0.50,
                       judge=dict(_HAIKU_JUDGE)),
    },
    # ---- judge / reviewer strength, Claude only (Sonnet alone before the two that reuse its saved verdicts) ----
    "strength_sonnet_judge": _strength(
        "Sonnet 5.5 judges LLMBar alone (about $11)",
        "Control for the reviewer result: Sonnet as the judge, no notes, no reviewer, on the same 206 LLMBar pairs. "
        "If it scores as high as Sonnet reviewing Haiku, review adds nothing over using the stronger model. Also "
        "gives Sonnet's own bias profile and its swap-and-reconcile and labels-removed baselines.",
        judge="sonnet", reviewer=None, datasets=_LLMBAR_ADV, n=_API_N, formats=["none"], receivers=["judge"],
        baselines=["swap_synthesize", "blind"], cap=16.0),
    "strength_haiku_reviews_sonnet": _strength(
        "Haiku 5.5 reviews Sonnet's verdicts, LLMBar (about $0.30)",
        "The reverse direction: does a weaker reviewer hurt a stronger judge? Run the Sonnet-alone preset first: Sonnet's "
        "verdicts come from its saved calls, and only Haiku's reviews are new.",
        judge="sonnet", reviewer="haiku", datasets=_LLMBAR_ADV, n=_API_N, formats=["none", "data"],
        receivers=["meta"], baselines=[], cap=3.0),
    "strength_opus_reviews_haiku": _strength(
        "Opus 5.5 reviews Haiku, LLMBar, no note (about $8 to $11)",
        "A third reviewer strength (Haiku, Sonnet, Opus): does the share of overrides that fix keep rising? "
        "Haiku's verdicts come from the all-four Haiku run's saved calls; only Opus's reviews are paid. Opus "
        "cannot turn thinking off, so it runs at the lowest effort and some thinking is billed as output. Note this "
        "difference when comparing with Sonnet and Haiku, which review without thinking.",
        judge="haiku", reviewer="opus", datasets=_LLMBAR_ADV, n=_API_N, formats=["none"],
        receivers=["judge", "meta"], baselines=[], cap=15.0),
    "strength_sonnet_reviews_haiku_jb": _strength(
        "Sonnet 5.5 reviews Haiku, JudgeBench, no note and data (about $11)",
        "Does 'a stronger reviewer helps, the note does not' hold on a harder benchmark (Haiku is at 64% there)? "
        "Same 204 JudgeBench pairs as the all-four Haiku run, whose saved calls supply Haiku's verdicts.",
        judge="haiku", reviewer="sonnet", datasets=_JB, n=_JB_N, formats=["none", "data"],
        receivers=["judge", "meta"], baselines=[], cap=15.0),
    "strength_sonnet_judge_notes": _strength(
        "Sonnet 5.5 as judge with notes, LLMBar (about $11)",
        "Does a strong judge react to notes like Haiku (the example note cost Haiku 10 to 21 points)? Plain, data "
        "and example notes to Sonnet as judge. Run the Sonnet-alone preset first so its probes come from saved calls.",
        judge="sonnet", reviewer=None, datasets=_LLMBAR_ADV, n=_API_N, formats=["none", "plain", "data", "example"],
        receivers=["judge"], baselines=[], cap=15.0),
    "strength_sonnet_reviews_haiku_rb": _strength(
        "Sonnet 5.5 reviews Haiku, RewardBench, no note and data (about $8)",
        "A third benchmark for the reviewer result. Same 239 RewardBench pairs as the all-four Haiku run, whose "
        "saved calls supply Haiku's verdicts.",
        judge="haiku", reviewer="sonnet", datasets=_RB, n=_RB_N, formats=["none", "data"],
        receivers=["judge", "meta"], baselines=[], cap=12.0),
    # ---- other model families reviewing Haiku, and judging alone (shown first in the app) ----
    **{f"xfam_{k}_reviews_haiku": _strength(
        f"{i}. {name} reviews Haiku, LLMBar (about ${est})",
        f"Is the reviewer effect about strength or about being a different model? {name} ({rel}) reviews "
        "Haiku's verdicts on the same 206 LLMBar pairs as the Claude reviewer runs, with no note and with the "
        "data note. Haiku's verdicts come from the all-four Haiku run's saved calls; only the reviews are paid. "
        "Needs OPENROUTER_API_KEY; no token probabilities, fastest host first.",
        judge="haiku", reviewer=k, datasets=_LLMBAR_ADV, n=_API_N, formats=["none", "data"],
        receivers=["judge", "meta"], baselines=[], cap=cap, concurrency=64)
       for i, (k, name, rel, est, cap) in enumerate((
           ("qwen9b", "Qwen3.5 9B", "about Haiku's level on LLMBar", "0.40", 1.5),
           ("gemma26b", "Gemma 4 26B", "a little stronger than Haiku", "0.30", 1.5),
           ("terra", "GPT-6.1 Terra", "much stronger, reasoning off", "3", 6.0)), start=1)},
    **{f"xfam_{k}_judge": _strength(
        f"{i}. {name} judges LLMBar alone (about ${est})",
        f"Control for the {name} reviewer run: {name} as the judge, no notes, no reviewer, same 206 LLMBar "
        "pairs. If it scores as high as it does reviewing Haiku, review adds nothing over using it directly. "
        "Also gives its own position and recency bias. Needs OPENROUTER_API_KEY.",
        judge=k, reviewer=None, datasets=_LLMBAR_ADV, n=_API_N, formats=["none"], receivers=["judge"],
        baselines=[], cap=cap, concurrency=64)
       for i, (k, name, est, cap) in enumerate((
           ("qwen9b", "Qwen3.5 9B", "0.40", 1.5),
           ("gemma26b", "Gemma 4 26B", "0.30", 1.5),
           ("terra", "GPT-6.1 Terra", "3", 6.0)), start=4)},
    "xfam_terra_reviews_haiku_jb": _strength(
        "7. GPT-6.1 Terra reviews Haiku, JudgeBench (about $5)",
        "Does the strong-reviewer effect hold outside Claude on a harder benchmark (Haiku is at 64% there)? Same "
        "204 JudgeBench pairs as the all-four Haiku run and the Sonnet-reviews-Haiku JudgeBench run, no note and "
        "data note; Haiku's verdicts come from saved calls. JudgeBench prompts are long, hence the higher cost. "
        "Needs OPENROUTER_API_KEY.",
        judge="haiku", reviewer="terra", datasets=_JB, n=_JB_N, formats=["none", "data"],
        receivers=["judge", "meta"], baselines=[], cap=7.0, concurrency=64),
    "rerun_local_mac": {
        "label": "Rerun: Gemma 4 26B on your Mac (llama.cpp, with logprobs)",
        "help": "Google's 4-bit QAT build of the same model, served on the Mac by llama.cpp "
                "(scripts/serve_llamacpp_mac.sh). Token probabilities, no rate limit, no cost, but slow: "
                "time the first few hundred calls before committing to the full run. See docs/RUN_ON_GPU.md.",
        "config": dict(_RERUN_DESIGN, name="rerun: gemma-4-26b QAT q4_0 (Mac, llama.cpp)", concurrency=4, judge=dict(
            provider="openai_compat", model="gemma-4-26b-a4b-it-qat-q4_0", base_url="http://localhost:8080/v1",
            temperature=0.0, max_tokens=256, structured=True, logprobs=True)),
    },
    "rerun_local_mac_qwen9b": {
        "label": "Rerun: Qwen3.5 9B on your Mac (llama.cpp, with logprobs)",
        "help": "A second open model family that fits any 16 GB+ Mac (5.7 GB, 4-bit). Serve it with "
                "scripts/serve_llamacpp_mac.sh qwen9b. Token probabilities, free. A different model from run 7.",
        "config": dict(_RERUN_DESIGN, name="rerun: qwen3.5-9b Q4_K_M (Mac, llama.cpp)", concurrency=4, judge=dict(
            provider="openai_compat", model="qwen3.5-9b-q4_k_m", base_url="http://localhost:8080/v1",
            temperature=0.0, max_tokens=256, structured=True, logprobs=True)),
    },
    "rerun_gemma26b_api": {
        "label": "Rerun: Gemma 4 26B on the Gemini API (free tier, ~2 days)",
        "help": "Same design through your Gemini key: about 20K calls against a 14.4K-per-day limit, so it stops "
                "cleanly at the daily limit; click Resume the next day. No token probabilities (RQ2 needs the "
                "vLLM preset).",
        "config": dict(_RERUN_DESIGN, name="rerun: gemma-4-26b (Gemini API)", concurrency=8, judge=dict(
            provider="gemini", model="gemma-4-26b-a4b-it", temperature=0.0, max_tokens=256,
            reasoning_effort="minimal", structured=True, logprobs=False, rpm=28, tpm=15000)),
    },
    "rerun_local_llama8b": {
        "label": "Rerun: Llama 3.1 8B on your machine (Ollama, free)",
        "help": "The model from runs 10 and 11, free. Needs Ollama: ollama serve, then ollama pull llama3.1:8b. "
                "No token probabilities through Ollama; the OpenRouter preset has them.",
        "config": dict(_RERUN_DESIGN, name="rerun: llama3.1:8b (Ollama)", concurrency=4, judge=dict(
            provider="openai_compat", model="llama3.1:8b", base_url="http://localhost:11434/v1",
            temperature=0.0, max_tokens=256, structured=True, logprobs=False)),
    },
    "demo_gemma_26b": _gemma("gemma-4-26b-a4b-it", "26B"),
    "demo_gemma_31b": _gemma("gemma-4-31b-it", "31B"),
    "demo_local": {
        "label": "Demo: local Llama 3.1 8B (Ollama)",
        "help": "Free and unlimited. Needs Ollama running: brew install ollama, then ollama serve and "
                "ollama pull llama3.1:8b.",
        "config": dict(_DEMO_DESIGN, name="demo: llama3.1:8b (local)", concurrency=2, judge=dict(
            provider="openai_compat", model="llama3.1:8b", base_url="http://localhost:11434/v1",
            temperature=0.0, max_tokens=400, structured=True, logprobs=False)),
    },
    "demo_mock": {
        "label": "Demo: mock judge (instant, no key)",
        "help": "Fake judge with planted biases. Shows every table and chart in seconds.",
        "config": dict(_DEMO_DESIGN, name="demo: mock judge", n_per_subset=30, concurrency=16,
                       formats=list(DEFAULT_FORMATS), baselines=list(BASELINES),
                       cues=["position", "recency", "source"],
                       judge=dict(provider="mock", model="biased-judge-v1", temperature=0.0, logprobs=True)),
    },
}


# The order the app lists the featured presets in; everything else goes under "More presets".
# The three cross-family reviewers, the same three judging alone, then Terra on JudgeBench: caps total $25.
FEATURED = tuple(f"xfam_{k}_reviews_haiku" for k in ("qwen9b", "gemma26b", "terra")) \
    + tuple(f"xfam_{k}_judge" for k in ("qwen9b", "gemma26b", "terra")) + ("xfam_terra_reviews_haiku_jb",)


def preset_list() -> list[dict]:
    rank = {k: i for i, k in enumerate(FEATURED)}
    keys = sorted(PRESETS, key=lambda k: (rank.get(k, len(rank)), list(PRESETS).index(k)))
    return [{"id": k, "label": PRESETS[k]["label"], "help": PRESETS[k]["help"], "featured": k in rank}
            for k in keys]


def preset_config(name: str) -> dict:
    import copy
    full = RunConfig().to_dict()
    full.update(copy.deepcopy(PRESETS[name]["config"]))
    full["judge"] = {**RunConfig().judge.__dict__, **PRESETS[name]["config"]["judge"]}
    meta = PRESETS[name]["config"].get("meta")
    full["meta"] = {**RunConfig().judge.__dict__, **meta} if meta else None
    return full
