"""Run configuration (JSON-serializable)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cues import CUES
from .prompts import FORMATS
from .providers import ModelSettings

BASELINES = ("swap_tie", "majority", "swap_synthesize")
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
    formats: list[str] = field(default_factory=lambda: list(FORMATS))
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
