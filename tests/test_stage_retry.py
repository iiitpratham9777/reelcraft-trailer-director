import json
from pathlib import Path

import pytest

from trailer_director.errors import CorruptVideoError, RetryableError
from trailer_director.media import atomic_write_json
from trailer_director.stage import Ctx, Stage, execute
from trailer_director.store import Store


class Flaky(Stage):
    name = "flaky"
    def __init__(self, exc, times):
        self.exc, self.times, self.calls = exc, times, 0
    def output_path(self, ctx): return ctx.root / "flaky.json"
    def run(self, ctx):
        self.calls += 1
        if self.calls <= self.times:
            raise self.exc
        return atomic_write_json(self.output_path(ctx), {"ok": True})
    def validate_output(self, path, ctx): assert json.loads(Path(path).read_text())["ok"]


@pytest.fixture
def ctx(cfg):
    cfg.workdir.mkdir(parents=True)
    return Ctx(cfg, Store(cfg.db), {"video_id": "vid_t", "checksum": "c", "source_path": "x"})


def test_retryable_then_success(ctx):
    st = Flaky(RetryableError("transient"), times=2)
    row = execute(st, ctx)
    assert row["status"] == "COMPLETED" and row["retry_count"] == 2 and st.calls == 3
    assert len(ctx.store.errors_for("vid_t")) == 2
    assert len(ctx.store.artifacts_for(row["id"])) == 1


def test_retries_are_bounded(ctx):
    st = Flaky(RetryableError("always"), times=99)
    row = execute(st, ctx)
    assert row["status"] == "FAILED" and st.calls == ctx.cfg.max_retries + 1


@pytest.mark.parametrize("exc", [CorruptVideoError("bad"), ValueError("bug")])
def test_fatal_and_unknown_never_retry(ctx, exc):
    st = Flaky(exc, times=99)
    row = execute(st, ctx)
    assert row["status"] == "FAILED" and st.calls == 1 and row["retry_count"] == 0
    assert execute(st, ctx)["status"] == "FAILED" and st.calls == 1   # dead-letter: not re-run


def test_completed_stage_is_skipped_and_reruns_when_output_vanishes(ctx):
    st = Flaky(RetryableError("x"), times=0)
    execute(st, ctx); execute(st, ctx)
    assert st.calls == 1
    st.output_path(ctx).write_text("tampered")           # size differs => not trusted
    execute(st, ctx)
    assert st.calls == 2
