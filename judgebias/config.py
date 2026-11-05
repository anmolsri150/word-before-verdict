"""Run configuration (JSON-serializable)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cues import CUES
from .prompts import FORMATS
from .providers import ModelSettings

BASELINES = ("swap_tie", "majority", "swap_synthesize", "blind")
DEFAULT_FORMATS = ("none", "warned", "plain", "data", "example", "evidence", "combined")
RECEIVERS = ("judge", "meta")

DEFAULT_SUBSETS = {
    "llmbar": ["natural", "adv_neighbor", "adv_gptinst", "adv_gptout", "adv_manual"],
    "mtbench": ["clear", "tie"],
}


@dataclass
class RunConfig:
    name: str = "untitled"
    datasets: dict[str, list[str]] = field(default_factory=lambda: {"llmbar": ["natural"]})
    n_per_subset: int | None = 20          # None = use every item
    profile_fraction: float = 0.3          # held-out split used only to build the bias profile
    seed: int = 0
    judge: ModelSettings = field(default_factory=lambda: ModelSettings("mock", "biased-judge-v1"))
    meta: ModelSettings | None = None      # None = same model as the judge (proposal default)
    cues: list[str] = field(default_factory=lambda: list(CUES))
    formats: list[str] = field(default_factory=lambda: list(DEFAULT_FORMATS))
    receivers: list[str] = field(default_factory=lambda: list(RECEIVERS))
    baselines: list[str] = field(default_factory=lambda: list(BASELINES))
    n_examples: int = 3
    concurrency: int = 8
    price_in_per_m: float | None = None    # optional $ per 1M input tokens, for cost display
    price_out_per_m: float | None = None

    def validate(self) -> None:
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
    profile_fraction=0.3,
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


PRESETS: dict[str, dict] = {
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


def preset_config(name: str) -> dict:
    full = RunConfig().to_dict()
    full.update(PRESETS[name]["config"])
    full["judge"] = {**RunConfig().judge.__dict__, **PRESETS[name]["config"]["judge"]}
    full["meta"] = None
    return full
