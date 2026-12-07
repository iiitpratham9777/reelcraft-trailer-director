import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import trailer_director.stages as stages
from trailer_director.errors import AlreadyRunning, CorruptVideoError
from trailer_director.media import probe
from trailer_director.pipeline import Pipeline, PipelineFailed

ROOT = Path(__file__).resolve().parents[1]


def ckpts(p, vid):
    return {(r["stage"], r["segment_id"]): r for r in p.store.rows(vid)}


def test_end_to_end(cfg, demo_video):
    p = Pipeline(cfg)
    res = p.run(demo_video)
    meta = probe(res["trailer"])
    assert meta["video_codec"] == "h264" and meta["has_audio"]
    assert abs(meta["duration_s"] - 12.0) < 0.8
    assert (meta["width"], meta["height"]) == (1280, 720)
    assert json.loads(Path(res["validation"]).read_text())["passed"]
    plan = json.loads(Path(res["plan"]).read_text())
    assert len(plan["ordering"]) >= 3 and len(set(plan["ordering"])) == len(plan["ordering"])
    assert res["segments_total"] == 8                       # all 8 synthetic scenes detected


def test_rerun_is_a_noop(cfg, demo_video):
    p = Pipeline(cfg)
    r1 = p.run(demo_video)
    before = ckpts(p, r1["video_id"])
    mtime = Path(r1["trailer"]).stat().st_mtime_ns
    r2 = p.run(demo_video)
    after = ckpts(p, r1["video_id"])
    assert {k: v["completion_time"] for k, v in before.items()} == \
           {k: v["completion_time"] for k, v in after.items()}
    assert Path(r2["trailer"]).stat().st_mtime_ns == mtime
    for row in after.values():
        assert len(p.store.artifacts_for(row["id"])) == 1   # never duplicated


def test_config_change_invalidates_only_dependents(cfg, demo_video):
    r1 = Pipeline(cfg).run(demo_video)
    p2 = Pipeline(cfg.with_(target_duration_s=8.0))
    before = ckpts(p2, r1["video_id"])
    r2 = p2.run(demo_video)
    after = ckpts(p2, r1["video_id"])
    for key in [k for k in before if k[0] in ("ingest", "detect", "extract", "analyze", "rank")]:
        assert before[key]["completion_time"] == after[key]["completion_time"], key   # untouched
    assert after[("plan", "")]["completion_time"] > before[("plan", "")]["completion_time"]
    assert abs(probe(r2["trailer"])["duration_s"] - 8.0) < 0.8


def test_kill_mid_pipeline_then_resume(cfg, demo_video):
    """SIGKILL while the 3rd segment is being analysed; restart must skip 1-2, redo 3, dup nothing."""
    cmd = [sys.executable, "-m", "trailer_director", "run", str(demo_video), "--out", str(cfg.workdir),
           "--workers", "1", "--target", "12"]
    env = {**os.environ, "TD_KILL_AT": "analyze:3", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True)
    assert proc.returncode == -signal.SIGKILL

    p = Pipeline(cfg)
    vid = p.store._all("SELECT video_id FROM videos")[0]["video_id"]
    an = [r for r in p.store.rows(vid, stage="analyze")]
    assert sorted(r["status"] for r in an) == ["COMPLETED", "COMPLETED", "PROCESSING"]
    done_before = {r["segment_id"]: (r["completion_time"], r["output_checksum"])
                   for r in an if r["status"] == "COMPLETED"}
    extract_before = {r["segment_id"]: r["completion_time"] for r in p.store.rows(vid, stage="extract")}

    env.pop("TD_KILL_AT")
    out = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True)
    assert out.returncode == 0, out.stderr.decode()[-800:]

    rows = ckpts(p, vid)
    assert all(r["status"] == "COMPLETED" for r in rows.values())
    for sid, (t, h) in done_before.items():                # finished work was NOT redone
        r = rows[("analyze", sid)]
        assert r["completion_time"] == t and r["output_checksum"] == h
    for sid, t in extract_before.items():                  # incl. the killed segment's extract
        assert rows[("extract", sid)]["completion_time"] == t
    assert all(len(p.store.artifacts_for(r["id"])) == 1 for r in rows.values())
    assert not list(cfg.workdir.rglob("*.part*"))          # no orphaned partial files
    assert json.loads(Path(out.stdout.decode().split('"validation": "')[1].split('"')[0]).read_text())["passed"]


def test_corrupted_output_is_detected_and_rebuilt(cfg, demo_video):
    p = Pipeline(cfg)
    r = p.run(demo_video)
    row = next(x for x in p.store.rows(r["video_id"], stage="analyze"))
    good = Path(row["output_path"]).read_text()
    Path(row["output_path"]).write_text(good.replace("0", "1", 5))     # same-ish size, wrong hash
    r2 = p.run(demo_video)
    assert r2["recovery"]["corrupted_outputs"] == 1
    assert Path(row["output_path"]).read_text() == good


def test_truncated_video_fails_fast_without_retry_storm(cfg, demo_video, tmp_path):
    bad = tmp_path / "trunc.mp4"
    bad.write_bytes(Path(demo_video).read_bytes()[:40_000])
    p = Pipeline(cfg)
    with pytest.raises(PipelineFailed):
        p.run(bad)
    vid = p.store._all("SELECT video_id FROM videos")[0]["video_id"]
    [row] = p.store.rows(vid, stage="ingest")
    assert row["status"] == "FAILED" and row["retry_count"] == 0
    assert p.store.errors_for(vid)[0]["error_class"] == "CorruptVideoError"
    assert not p.store.rows(vid, stage="detect")           # nothing downstream was attempted


def test_degrades_when_one_segment_fails_then_dead_letter_retry(cfg, demo_video, monkeypatch):
    real = stages.analyze_clip
    state = {"poison": True}

    def flaky(path, **kw):
        if state["poison"] and "seg_000072_000144" in str(path):
            raise CorruptVideoError("synthetic corrupt segment")
        return real(path, **kw)
    monkeypatch.setattr(stages, "analyze_clip", flaky)
    p = Pipeline(cfg)
    r = p.run(demo_video)
    assert len(r["segments_failed"]) == 1 and Path(r["trailer"]).exists()
    seg = r["segments_failed"][0]
    assert all(seg not in s for s in json.loads(Path(r["plan"]).read_text())["ordering"])

    state["poison"] = False
    assert p.store.force_retry(seg) == 1                    # ops re-drive (POST /segments/{id}/retry)
    r2 = p.run(demo_video)
    assert r2["segments_failed"] == []


def test_too_many_failures_aborts(cfg, demo_video, monkeypatch):
    monkeypatch.setattr(stages, "analyze_clip", lambda *a, **k: (_ for _ in ()).throw(CorruptVideoError("x")))
    with pytest.raises(PipelineFailed):
        Pipeline(cfg).run(demo_video)


def test_single_runner_per_video(cfg, demo_video):
    p = Pipeline(cfg)
    video = p.register(demo_video)
    with p.lock(video["video_id"]):
        with pytest.raises(AlreadyRunning):
            p.run(demo_video)


def test_source_without_audio_still_produces_audible_track(cfg, tmp_path):
    from synth import make_video
    v = make_video(tmp_path / "silent.mp4", scenes=5, scene_s=3.0, audio=False)
    r = Pipeline(cfg.with_(target_duration_s=9.0)).run(v)
    m = probe(r["trailer"])
    assert m["has_audio"] and abs(m["duration_s"] - 9.0) < 0.8
