"""Dataclasses for experiments, code variants, techniques, and results."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class RunResults:
    val_bpb: Optional[float] = None
    val_loss: Optional[float] = None
    steps: Optional[int] = None
    ms_per_step: Optional[float] = None
    artifact_mb: Optional[float] = None       # quantized model only, SI MB (bytes / 1e6)
    submission_mb: Optional[float] = None     # total submission = code + quant model, SI MB. The 16.0 cap applies here.
    peak_mem_mb: Optional[float] = None
    training_time_ms: Optional[float] = None
    raw_log: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw_log", None)
        d.pop("extra", None)
        return {k: v for k, v in d.items() if v is not None}


@dataclass
class CodeVariant:
    id: str
    name: str
    created_at: str
    description: str = ""
    parent_variant_id: Optional[str] = None
    diff_from_parent: str = ""
    full_code: str = ""
    line_count: int = 0
    sha256: str = ""


@dataclass
class Experiment:
    id: str
    status: str = "planned"
    parent_id: Optional[str] = None
    created_at: str = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    config_json: str = "{}"
    env_overrides_json: str = "{}"
    code_variant_id: Optional[str] = None
    run_type: str = "full"
    seed: int = 1337
    notes: str = ""
    tags: str = ""
    results: Optional[RunResults] = None

    @property
    def config(self) -> dict:
        return json.loads(self.config_json)

    @property
    def env_overrides(self) -> dict:
        return json.loads(self.env_overrides_json)

    @property
    def tag_list(self) -> list[str]:
        return [t.strip() for t in self.tags.split(",") if t.strip()]


@dataclass
class Technique:
    id: str
    name: str
    category: str = ""
    expected_bpb_delta: Optional[float] = None
    implementation_status: str = "not_started"
    description: str = ""
    code_snippet: str = ""
    interaction_notes: str = ""
    source_url: str = ""
    created_at: str = ""
