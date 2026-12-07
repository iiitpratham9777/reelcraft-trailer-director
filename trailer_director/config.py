from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

DEFAULT_WEIGHTS = {
    "semantic_relevance": 0.30,
    "visual_quality": 0.20,
    "action_intensity": 0.15,
    "aesthetic_score": 0.15,
    "diversity": 0.10,
    "temporal_importance": 0.10,
}


@dataclass(frozen=True)
class Config:
    # identity / storage
    pipeline_version: str = "1.0.0"
    workdir: Path = Path("outputs")
    db_path: Path | None = None            # default: <workdir>/trailer.db
    workers: int = 4                       # bounded CPU worker pool
    # retry
    max_retries: int = 3
    backoff_base_s: float = 0.5
    max_failed_segment_ratio: float = 0.25 # degrade gracefully up to this, then fail
    # scene detection
    detect_threshold: float = 0.35         # Bhattacharyya distance between HSV hists
    detect_sample_fps: float = 6.0
    min_scene_s: float = 1.5
    max_scene_s: float = 20.0
    # analysis
    backend: str = "heuristic"             # "heuristic" | "clip"
    logline: str = "a tense, visually striking story"
    n_keyframes: int = 8
    flow_width: int = 160
    # trailer
    target_duration_s: float = 30.0
    min_clip_s: float = 1.0
    max_clip_s: float = 4.0
    min_segments: int = 3
    max_segments: int = 24
    duration_tolerance: float = 0.08
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    out_width: int = 1280
    out_height: int = 720
    out_fps: int = 24
    fade_s: float = 0.12

    def __post_init__(self):
        object.__setattr__(self, "workdir", Path(self.workdir))
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("weights must sum to 1.0")

    @property
    def db(self) -> Path:
        return Path(self.db_path) if self.db_path else self.workdir / "trailer.db"

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def subset_hash(self, keys: tuple[str, ...]) -> str:
        d = {k: getattr(self, k) for k in sorted(keys)}
        raw = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:10]

    def as_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=str))
