"""Stage template + the single execute() path every stage goes through."""
from __future__ import annotations

import hashlib
import logging
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from . import faults
from .config import Config
from .errors import FatalError, UpstreamMissingError, is_retryable
from .ids import sha256_file
from .store import Store

log = logging.getLogger("trailer")


@dataclass
class Ctx:
    cfg: Config
    store: Store
    video: dict
    segment: dict | None = None
    extra: dict = field(default_factory=dict)

    @property
    def video_id(self): return self.video["video_id"]
    @property
    def segment_id(self): return self.segment["segment_id"] if self.segment else ""
    @property
    def root(self) -> Path: return self.cfg.workdir / self.video_id
    @property
    def seg_dir(self) -> Path: return self.root / "segments" / self.segment_id


class Stage(ABC):
    name: str = ""
    scope: str = "video"                 # "video" | "segment"
    config_keys: tuple[str, ...] = ()    # only these config fields invalidate this stage
    model_version: str = ""

    def upstream(self, ctx: Ctx) -> list[tuple[str, str]]:
        """[(stage, segment_id)] whose output checksums feed this stage's fingerprint."""
        return []

    def extra_fingerprint(self, ctx: Ctx) -> str:
        return ""

    @abstractmethod
    def output_path(self, ctx: Ctx) -> Path: ...
    @abstractmethod
    def run(self, ctx: Ctx) -> Path: ...
    @abstractmethod
    def validate_output(self, path: Path, ctx: Ctx) -> None: ...
    def validate_input(self, ctx: Ctx) -> None: ...

    # -- fingerprint = hash(everything that should invalidate this result) --
    def fingerprint(self, ctx: Ctx) -> str:
        parts = [self.name, ctx.cfg.pipeline_version, self.model_version,
                 ctx.cfg.subset_hash(self.config_keys), self.extra_fingerprint(ctx)]
        for st, seg in self.upstream(ctx):
            row = ctx.store.get(ctx.video_id, seg, st, ctx.cfg.pipeline_version)
            if not row or row["status"] != "COMPLETED":
                raise UpstreamMissingError(f"{self.name} needs {st}[{seg or 'video'}] COMPLETED")
            parts.append(f"{st}:{seg}:{row['output_checksum']}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:24]


def _output_ok(row: dict) -> bool:
    p = row.get("output_path")
    return bool(p) and Path(p).exists() and Path(p).stat().st_size == row.get("output_size")


def execute(stage: Stage, ctx: Ctx) -> dict:
    """Idempotent: skip if COMPLETED with matching fingerprint; else claim/run/validate/commit."""
    cfg, store = ctx.cfg, ctx.store
    tag = f"{stage.name}[{ctx.segment_id or ctx.video_id}]"
    fp = stage.fingerprint(ctx)            # may raise UpstreamMissingError (fatal)
    row = store.ensure(ctx.video_id, ctx.segment_id, stage.name, cfg.pipeline_version,
                       model_version=stage.model_version,
                       config_version=cfg.subset_hash(stage.config_keys))

    if row["status"] == "COMPLETED":
        if row["input_fingerprint"] == fp and _output_ok(row):
            log.debug("skip %s (already complete)", tag)
            return row
        log.info("invalidate %s (inputs/config/output changed)", tag)
        store.reset(row["id"], clear_retries=True)
    elif row["status"] == "FAILED":
        return row                                    # dead-letter until force_retry()

    while True:
        row = store.get_by_id(row["id"])
        if not store.claim(row["id"]):
            return store.get_by_id(row["id"])         # another worker owns it
        faults.point("claimed", stage.name)
        try:
            stage.validate_input(ctx)
            out = Path(stage.run(ctx))
            stage.validate_output(out, ctx)           # gate BEFORE the COMPLETED write
            store.complete_atomic(row["id"], out, sha256_file(out), out.stat().st_size, fp)
            log.info("done  %s", tag)
            return store.get_by_id(row["id"])
        except Exception as e:                        # noqa: BLE001 - classified below
            retry = is_retryable(e)
            store.record_error(row["id"], e, retry)
            n = store.get_by_id(row["id"])["retry_count"]
            if retry and n < cfg.max_retries:
                store.mark_retrying(row["id"], e)
                delay = cfg.backoff_base_s * 2 ** n * (0.5 + random.random())
                log.warning("retry %s in %.2fs (%s: %s)", tag, delay, type(e).__name__, e)
                time.sleep(delay)
                continue
            store.mark_failed(row["id"], e)
            log.error("FAIL  %s: %s: %s", tag, type(e).__name__, e)
            return store.get_by_id(row["id"])
