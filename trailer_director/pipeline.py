"""Orchestrator: register -> lock -> resume scan -> DAG execution with a bounded pool."""
from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    import msvcrt

    class _FcntlCompat:
        LOCK_EX = 1
        LOCK_NB = 0
        LOCK_UN = 2

        @staticmethod
        def flock(file, operation):
            # msvcrt locks a byte range, so keep one byte in the shared lock file.
            file.seek(0, os.SEEK_END)
            if file.tell() == 0:
                file.write(b"\0")
                file.flush()
            file.seek(0)
            mode = msvcrt.LK_UNLCK if operation == _FcntlCompat.LOCK_UN else msvcrt.LK_NBLCK
            try:
                msvcrt.locking(file.fileno(), mode, 1)
            except OSError as exc:
                if operation == _FcntlCompat.LOCK_EX:
                    raise BlockingIOError() from exc
                raise

    fcntl = _FcntlCompat()

from .config import Config
from .errors import AlreadyRunning, FatalError, TrailerError
from .ids import sha256_file, video_id_for
from .stage import Ctx, execute
from .stages import (AnalyzeStage, AssembleStage, DetectStage, ExtractStage, FinalValidateStage,
                     IngestStage, PlanStage, RankStage, RenderStage, _load)
from .store import Store

log = logging.getLogger("trailer")


class PipelineFailed(TrailerError):
    pass


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        cfg.workdir.mkdir(parents=True, exist_ok=True)
        self.store = Store(cfg.db)

    # ---- registration (idempotent, content-addressed) ----------------------
    def register(self, source) -> dict:
        source = Path(source).resolve()
        if not source.is_file():
            raise FatalError(f"source not found: {source}")
        checksum = sha256_file(source)
        vid = video_id_for(checksum)
        self.store.upsert_video(vid, source, checksum)
        return self.store.get_video(vid)

    # ---- single-writer lock per video (kernel releases it if we are SIGKILLed) --
    @contextmanager
    def lock(self, video_id):
        d = self.cfg.workdir / video_id
        d.mkdir(parents=True, exist_ok=True)
        f = open(d / ".lock", "a+b")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            raise AlreadyRunning(f"{video_id} is already being processed")
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()

    # ---- resume scan -------------------------------------------------------
    def resume_scan(self, video_id) -> dict:
        """Holding the lock => every PROCESSING row is orphaned by a dead worker."""
        s = self.store
        stale = s.requeue_stale(video_id)
        corrupted = 0
        for row in s.rows(video_id, status="COMPLETED"):
            p = row["output_path"]
            ok = bool(p) and Path(p).exists()
            ok = ok and Path(p).stat().st_size == row["output_size"] and sha256_file(p) == row["output_checksum"]
            if not ok:
                log.warning("completed output failed verification, redoing %s[%s]", row["stage"], row["segment_id"])
                s.reset(row["id"], clear_retries=True); corrupted += 1
        retried = s.requeue_retryable_failed(video_id, self.cfg.max_retries)
        for part in (self.cfg.workdir / video_id).rglob("*.part*"):   # orphaned partial writes
            part.unlink(missing_ok=True)
        return {"requeued_stale": stale, "corrupted_outputs": corrupted, "retryable_failed": retried}

    # ---- main entry --------------------------------------------------------
    def run(self, source=None, *, video_id=None) -> dict:
        video = self.store.get_video(video_id) if video_id else self.register(source)
        if video is None:
            raise FatalError(f"unknown video_id {video_id}")
        with self.lock(video["video_id"]):
            recovery = self.resume_scan(video["video_id"])
            result = self._run_locked(video)
            result["recovery"] = recovery
            return result

    def _must(self, row, what):
        if row["status"] != "COMPLETED":
            raise PipelineFailed(f"{what} {row['status']}: {row.get('error_message')}")
        return row

    def _run_locked(self, video) -> dict:
        cfg, store = self.cfg, self.store
        base = Ctx(cfg, store, video)
        self._must(execute(IngestStage(), base), "ingest")
        video = store.get_video(video["video_id"])           # now has duration/fps
        base = Ctx(cfg, store, video)
        self._must(execute(DetectStage(), base), "detect")
        segments = _load(DetectStage().output_path(base))["segments"]

        # --- segment-scoped stages: bounded worker pool ---
        def seg_job(seg):
            ctx = Ctx(cfg, store, video, segment=seg)
            r = execute(ExtractStage(), ctx)
            if r["status"] == "COMPLETED":
                r = execute(AnalyzeStage(), ctx)
            return seg["segment_id"], r["status"]

        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            statuses = dict(pool.map(seg_job, segments))
        ok_ids = sorted(k for k, v in statuses.items() if v == "COMPLETED")
        failed = sorted(k for k, v in statuses.items() if v != "COMPLETED")
        if len(failed) > cfg.max_failed_segment_ratio * len(segments) or not ok_ids:
            raise PipelineFailed(f"{len(failed)}/{len(segments)} segments failed (> allowed ratio)")
        if failed:
            log.warning("continuing without %d failed segment(s): %s", len(failed), failed)

        # --- video-scoped: rank + plan ---
        gctx = Ctx(cfg, store, video, extra={"analyzed_ids": ok_ids})
        self._must(execute(RankStage(), gctx), "rank")
        self._must(execute(PlanStage(), gctx), "plan")
        plan = _load(PlanStage().output_path(gctx))

        # --- render selected segments (pool), assemble, validate ---
        seg_by_id = {s["segment_id"]: s for s in segments}
        clip_by_id = {c["segment_id"]: c for c in plan["selected_segments"]}

        def render_job(sid):
            ctx = Ctx(cfg, store, video, segment=seg_by_id[sid], extra={"clip": clip_by_id[sid]})
            return sid, execute(RenderStage(), ctx)

        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            for sid, r in pool.map(render_job, plan["ordering"]):
                self._must(r, f"render[{sid}]")
        actx = Ctx(cfg, store, video, extra={"order": plan["ordering"]})
        self._must(execute(AssembleStage(), actx), "assemble")
        self._must(execute(FinalValidateStage(), actx), "validate")

        return {"video_id": video["video_id"], "trailer": str(AssembleStage().output_path(actx)),
                "plan": str(PlanStage().output_path(actx)),
                "validation": str(FinalValidateStage().output_path(actx)),
                "segments_total": len(segments), "segments_failed": failed,
                "selected": len(plan["ordering"]), "duration_s": plan["total_duration_s"]}
