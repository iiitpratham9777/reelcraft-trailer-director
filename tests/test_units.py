import random
import threading

import numpy as np
import pytest

from trailer_director import planner
from trailer_director.config import Config
from trailer_director.errors import *  # noqa: F401,F403
from trailer_director.errors import is_retryable
from trailer_director.ids import SegmentKey, video_id_for
from trailer_director.stages import DetectStage
from trailer_director.store import Store


def test_segment_id_is_pure_and_stable():
    k = SegmentKey("vid_x", 90, 150, "1.0.0")
    assert k.segment_id() == SegmentKey("vid_x", 90, 150, "1.0.0").segment_id()
    assert k.segment_id() != SegmentKey("vid_x", 90, 151, "1.0.0").segment_id()
    assert k.segment_id() != SegmentKey("vid_x", 90, 150, "1.0.1").segment_id()
    assert video_id_for("abc") == video_id_for("abc")


def test_retry_classifier_unknown_is_fatal():
    assert is_retryable(RetryableError()) and is_retryable(TimeoutError())
    assert is_retryable(ResourceExhausted()) and is_retryable(ModelLoadError())
    assert not is_retryable(CorruptVideoError()) and not is_retryable(SchemaValidationError())
    assert not is_retryable(ValueError("bug"))      # unknown => fatal, never a retry storm


def test_store_claim_is_exclusive(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    row = s.ensure("v", "seg", "extract", "1")
    wins = []
    barrier = threading.Barrier(16)

    def go():
        barrier.wait()
        wins.append(s.claim(row["id"]))
    ts = [threading.Thread(target=go) for _ in range(16)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sum(wins) == 1


def test_video_scoped_uniqueness_not_defeated_by_null(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    a, b = s.ensure("v", "", "rank", "1"), s.ensure("v", None, "rank", "1")
    assert a["id"] == b["id"] and len(s.rows("v")) == 1


def test_complete_requires_processing(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    row = s.ensure("v", "", "rank", "1")
    with pytest.raises(RuntimeError):
        s.complete_atomic(row["id"], "/x", "h", 1, "fp")      # still PENDING
    assert s.claim(row["id"])
    s.complete_atomic(row["id"], "/x", "h", 1, "fp")
    assert len(s.artifacts_for(row["id"])) == 1


def test_scene_length_enforcement():
    cfg = Config(min_scene_s=1.5, max_scene_s=10)
    out = DetectStage._enforce_lengths([0, 10, 400, 410, 500], 24, cfg)  # 10 & 410 make <1.5s scenes
    assert out[0] == 0 and out[-1] == 500
    lens = np.diff(out)
    assert lens.min() >= 36 and lens.max() <= 240


def _cands(n=12, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for i in range(n):
        e = r.normal(size=16); e /= np.linalg.norm(e)
        out.append({"segment_id": f"s{i:02d}", "start_s": i * 5.0, "end_s": i * 5.0 + 5.0,
                    "peak_offset_s": 2.0, "base_score": float(r.uniform(.3, .9)),
                    "scores": {k: float(r.uniform()) for k in
                               ("semantic_relevance", "visual_quality", "action_intensity",
                                "aesthetic_score", "temporal_importance")},
                    "embedding": e.tolist()})
    return sorted(out, key=lambda c: (-c["base_score"], c["segment_id"]))


def test_plan_is_deterministic_and_order_independent():
    cfg = Config(target_duration_s=14)
    base = planner.build_plan(_cands(), "v", 60, cfg)
    for seed in range(5):
        shuffled = _cands(); random.Random(seed).shuffle(shuffled)
        assert planner.build_plan(shuffled, "v", 60, cfg) == base
    planner.validate_plan(base, 12, cfg)
    assert abs(base["total_duration_s"] - 14) < 1e-6


def test_diversity_penalises_near_duplicates():
    cands = _cands(4)
    for c in cands:                       # make #1 and #2 identical in content, #1 slightly stronger
        c["embedding"] = cands[0]["embedding"] if c["segment_id"] in ("s00", "s01") else c["embedding"]
    cands[0]["base_score"], cands[1]["base_score"] = 0.80, 0.79
    cands[2]["base_score"] = 0.75
    cfg = Config(target_duration_s=8, max_clip_s=4)
    chosen, _ = planner.select(sorted(cands, key=lambda c: -c["base_score"]), cfg)
    ids = {c["segment_id"] for c in chosen}
    assert not {"s00", "s01"} <= ids      # twin pair is not selected together


def test_plan_validation_rejects_bad_plans():
    cfg = Config(target_duration_s=14)
    plan = planner.build_plan(_cands(), "v", 60, cfg)
    bad = {**plan, "ordering": plan["ordering"][:-1]}
    with pytest.raises(SchemaValidationError):
        planner.validate_plan(bad, 12, cfg)
    dup = {**plan, "selected_segments": plan["selected_segments"] + plan["selected_segments"][:1]}
    with pytest.raises(SchemaValidationError):
        planner.validate_plan(dup, 12, cfg)
