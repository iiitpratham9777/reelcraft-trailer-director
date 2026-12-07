"""Thin HTTP layer. Run:  uvicorn --factory trailer_director.api:create_app   (env TD_WORKDIR, TD_WORKERS)

Processing runs in background threads inside this process; the per-video flock guarantees one
runner per video, and POST .../resume after a crash is safe because everything is checkpointed.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import Config
from .errors import AlreadyRunning
from .pipeline import Pipeline

log = logging.getLogger("trailer.api")


class RegisterReq(BaseModel):
    path: str


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config(workdir=os.environ.get("TD_WORKDIR", "outputs"),
                        workers=int(os.environ.get("TD_WORKERS", "4")))
    pipe = Pipeline(cfg)
    running: dict[str, threading.Thread] = {}
    last_error: dict[str, str] = {}
    app = FastAPI(title="Autonomous Trailer Director")

    def _video(video_id):
        v = pipe.store.get_video(video_id)
        if not v:
            raise HTTPException(404, "unknown video_id")
        return v

    def _start(video_id) -> bool:
        t = running.get(video_id)
        if t and t.is_alive():
            return False

        def work():
            try:
                last_error.pop(video_id, None)
                pipe.run(video_id=video_id)
            except AlreadyRunning:
                pass
            except Exception as e:  # surfaced via /status
                log.exception("pipeline failed")
                last_error[video_id] = f"{type(e).__name__}: {e}"
        t = threading.Thread(target=work, daemon=True, name=f"pipe-{video_id}")
        running[video_id] = t
        t.start()
        return True

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/videos", status_code=201)
    def register(req: RegisterReq):
        try:
            return pipe.register(req.path)
        except Exception as e:
            raise HTTPException(400, str(e))

    @app.post("/videos/{video_id}/process", status_code=202)
    def process(video_id: str):
        _video(video_id)
        return {"video_id": video_id, "started": _start(video_id)}

    @app.post("/videos/{video_id}/resume", status_code=202)
    def resume(video_id: str):
        return process(video_id)

    @app.get("/videos/{video_id}/status")
    def status(video_id: str):
        _video(video_id)
        t = running.get(video_id)
        return {"video_id": video_id, "running": bool(t and t.is_alive()),
                "error": last_error.get(video_id), "stages": pipe.store.summary(video_id),
                "failures": [{k: e[k] for k in ("stage", "segment_id", "error_class", "message")}
                             for e in pipe.store.errors_for(video_id)][-20:]}

    @app.post("/segments/{segment_id}/retry")
    def retry(segment_id: str):
        n = pipe.store.force_retry(segment_id)
        if not n:
            raise HTTPException(404, "no FAILED checkpoint for that segment")
        return {"requeued": n, "next": "POST /videos/{id}/resume"}

    @app.get("/videos/{video_id}/results")
    def results(video_id: str):
        _video(video_id)
        root = cfg.workdir / video_id
        val = root / "final" / "trailer_validate.json"
        if not val.exists():
            raise HTTPException(409, "trailer not ready")
        return {"plan": json.loads((root / "plan" / "plan.json").read_text()),
                "validation": json.loads(val.read_text()),
                "trailer_url": f"/videos/{video_id}/trailer.mp4"}

    @app.get("/videos/{video_id}/trailer.mp4")
    def trailer(video_id: str):
        p = cfg.workdir / video_id / "final" / "trailer.mp4"
        if not p.exists():
            raise HTTPException(404, "not ready")
        return FileResponse(p, media_type="video/mp4")

    return app

