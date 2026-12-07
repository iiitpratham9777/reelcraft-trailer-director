"""Checkpoint store (SQLite, WAL). Same interface could be backed by Postgres.

Design notes
- segment_id is '' (not NULL) for video-scoped stages: SQLite/Postgres treat NULLs as
  distinct inside UNIQUE, so a NULL would silently defeat the idempotency constraint.
- claim() is a single conditional UPDATE -> exactly one claimant wins.
- complete_atomic() writes artifact + status in one BEGIN IMMEDIATE transaction and only
  succeeds if the row is still PROCESSING.
"""
from __future__ import annotations

import sqlite3
import threading
import time
import traceback as tb
from contextlib import contextmanager
from pathlib import Path

STATUSES = ("PENDING", "PROCESSING", "COMPLETED", "FAILED", "RETRYING", "SKIPPED")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS videos (
  video_id TEXT PRIMARY KEY, source_path TEXT NOT NULL, checksum TEXT NOT NULL,
  duration_s REAL, fps REAL, width INTEGER, height INTEGER, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS segments (
  segment_id TEXT PRIMARY KEY, video_id TEXT NOT NULL REFERENCES videos(video_id),
  start_s REAL NOT NULL, end_s REAL NOT NULL, frame_start INTEGER NOT NULL,
  frame_end INTEGER NOT NULL, pipeline_version TEXT NOT NULL,
  UNIQUE(video_id, frame_start, frame_end, pipeline_version));
CREATE TABLE IF NOT EXISTS checkpoints (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL, segment_id TEXT NOT NULL DEFAULT '', stage TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN {STATUSES}),
  output_path TEXT, output_checksum TEXT, output_size INTEGER,
  input_fingerprint TEXT, metadata TEXT,
  model_version TEXT, pipeline_version TEXT NOT NULL, config_version TEXT,
  start_time REAL, completion_time REAL, processing_duration_s REAL,
  retry_count INTEGER NOT NULL DEFAULT 0, error_message TEXT,
  UNIQUE(video_id, segment_id, stage, pipeline_version));
CREATE INDEX IF NOT EXISTS idx_ckpt_resume ON checkpoints(video_id, status, stage);
CREATE TABLE IF NOT EXISTS errors (
  id INTEGER PRIMARY KEY AUTOINCREMENT, checkpoint_id INTEGER REFERENCES checkpoints(id),
  error_class TEXT, retryable INTEGER, message TEXT, traceback TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS artifacts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id),
  path TEXT, checksum TEXT, kind TEXT, size_bytes INTEGER);
CREATE INDEX IF NOT EXISTS idx_art_ckpt ON artifacts(checkpoint_id);
"""


class Store:
    def __init__(self, db_path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        conn = self._conn()
        conn.executescript(SCHEMA)

    # -- connection / tx -------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60, isolation_level=None,
                                check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=FULL")
            c.execute("PRAGMA foreign_keys=ON")
            self._local.c = c
        return c

    @contextmanager
    def tx(self):
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except BaseException:
            c.execute("ROLLBACK")
            raise
        else:
            c.execute("COMMIT")

    def _one(self, sql, args=()):
        r = self._conn().execute(sql, args).fetchone()
        return dict(r) if r else None

    def _all(self, sql, args=()):
        return [dict(r) for r in self._conn().execute(sql, args).fetchall()]

    # -- videos / segments ----------------------------------------------
    def upsert_video(self, video_id, source_path, checksum, **meta):
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO videos(video_id,source_path,checksum,created_at)"
                      " VALUES(?,?,?,?)", (video_id, str(source_path), checksum, time.time()))
            c.execute("UPDATE videos SET source_path=? WHERE video_id=?",
                      (str(source_path), video_id))
            if meta:
                sets = ", ".join(f"{k}=?" for k in meta)
                c.execute(f"UPDATE videos SET {sets} WHERE video_id=?", (*meta.values(), video_id))

    def get_video(self, video_id):
        return self._one("SELECT * FROM videos WHERE video_id=?", (video_id,))

    def upsert_segments(self, rows: list[dict]):
        with self.tx() as c:
            for r in rows:
                c.execute("INSERT OR IGNORE INTO segments(segment_id,video_id,start_s,end_s,"
                          "frame_start,frame_end,pipeline_version) VALUES(?,?,?,?,?,?,?)",
                          (r["segment_id"], r["video_id"], r["start_s"], r["end_s"],
                           r["frame_start"], r["frame_end"], r["pipeline_version"]))

    def get_segment(self, segment_id):
        return self._one("SELECT * FROM segments WHERE segment_id=?", (segment_id,))

    # -- checkpoints ------------------------------------------------------
    def ensure(self, video_id, segment_id, stage, pv, *, model_version="", config_version=""):
        segment_id = segment_id or ""
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO checkpoints(video_id,segment_id,stage,status,"
                      "pipeline_version,model_version,config_version) VALUES(?,?,?,'PENDING',?,?,?)",
                      (video_id, segment_id, stage, pv, model_version, config_version))
        return self.get(video_id, segment_id, stage, pv)

    def get(self, video_id, segment_id, stage, pv):
        return self._one("SELECT * FROM checkpoints WHERE video_id=? AND segment_id=? AND "
                         "stage=? AND pipeline_version=?", (video_id, segment_id or "", stage, pv))

    def get_by_id(self, ckpt_id):
        return self._one("SELECT * FROM checkpoints WHERE id=?", (ckpt_id,))

    def claim(self, ckpt_id) -> bool:
        c = self._conn()
        cur = c.execute("UPDATE checkpoints SET status='PROCESSING', start_time=?, "
                        "completion_time=NULL, error_message=NULL "
                        "WHERE id=? AND status IN ('PENDING','RETRYING')", (time.time(), ckpt_id))
        return cur.rowcount == 1

    def complete_atomic(self, ckpt_id, output_path, checksum, size, fingerprint, metadata=""):
        with self.tx() as c:
            row = c.execute("SELECT status,start_time FROM checkpoints WHERE id=?",
                            (ckpt_id,)).fetchone()
            if row is None or row["status"] != "PROCESSING":
                raise RuntimeError(f"checkpoint {ckpt_id} not PROCESSING; refusing to complete")
            now = time.time()
            c.execute("DELETE FROM artifacts WHERE checkpoint_id=?", (ckpt_id,))   # exactly one
            c.execute("INSERT INTO artifacts(checkpoint_id,path,checksum,kind,size_bytes) "
                      "VALUES(?,?,?,?,?)", (ckpt_id, str(output_path), checksum, "output", size))
            c.execute("UPDATE checkpoints SET status='COMPLETED', completion_time=?, "
                      "processing_duration_s=?, output_path=?, output_checksum=?, output_size=?, "
                      "input_fingerprint=?, metadata=?, error_message=NULL WHERE id=?",
                      (now, now - (row["start_time"] or now), str(output_path), checksum, size,
                       fingerprint, metadata, ckpt_id))

    def record_error(self, ckpt_id, exc: BaseException, retryable: bool):
        with self.tx() as c:
            c.execute("INSERT INTO errors(checkpoint_id,error_class,retryable,message,traceback,"
                      "created_at) VALUES(?,?,?,?,?,?)",
                      (ckpt_id, type(exc).__name__, int(retryable), str(exc)[:2000],
                       "".join(tb.format_exception(exc))[-4000:], time.time()))

    def mark_retrying(self, ckpt_id, exc) -> int:
        with self.tx() as c:
            c.execute("UPDATE checkpoints SET status='RETRYING', retry_count=retry_count+1, "
                      "error_message=? WHERE id=?", (str(exc)[:500], ckpt_id))
            return c.execute("SELECT retry_count FROM checkpoints WHERE id=?",
                             (ckpt_id,)).fetchone()[0]

    def mark_failed(self, ckpt_id, exc):
        with self.tx() as c:
            c.execute("UPDATE checkpoints SET status='FAILED', error_message=?, completion_time=? "
                      "WHERE id=?", (f"{type(exc).__name__}: {exc}"[:500], time.time(), ckpt_id))

    def reset(self, ckpt_id, *, clear_retries=False):
        with self.tx() as c:
            c.execute("UPDATE checkpoints SET status='PENDING', output_path=NULL, "
                      "output_checksum=NULL, output_size=NULL, input_fingerprint=NULL, "
                      "error_message=NULL" + (", retry_count=0" if clear_retries else "") +
                      " WHERE id=?", (ckpt_id,))
            c.execute("DELETE FROM artifacts WHERE checkpoint_id=?", (ckpt_id,))

    # -- recovery / reporting -------------------------------------------------
    def requeue_stale(self, video_id) -> int:
        """Only call while holding the per-video lock: any PROCESSING row is then orphaned."""
        with self.tx() as c:
            return c.execute("UPDATE checkpoints SET status='PENDING' WHERE video_id=? AND "
                             "status='PROCESSING'", (video_id,)).rowcount

    def requeue_retryable_failed(self, video_id, max_retries) -> int:
        with self.tx() as c:
            return c.execute("UPDATE checkpoints SET status='PENDING' WHERE video_id=? AND "
                             "status='FAILED' AND retry_count<? AND id IN "
                             "(SELECT checkpoint_id FROM errors WHERE retryable=1)",
                             (video_id, max_retries)).rowcount

    def rows(self, video_id, status=None, stage=None):
        q, a = "SELECT * FROM checkpoints WHERE video_id=?", [video_id]
        if status:
            q += " AND status=?"; a.append(status)
        if stage:
            q += " AND stage=?"; a.append(stage)
        return self._all(q + " ORDER BY id", a)

    def summary(self, video_id) -> dict:
        out: dict = {}
        for r in self._all("SELECT stage,status,COUNT(*) n FROM checkpoints WHERE video_id=? "
                           "GROUP BY stage,status", (video_id,)):
            out.setdefault(r["stage"], {})[r["status"]] = r["n"]
        return out

    def errors_for(self, video_id):
        return self._all("SELECT e.*, c.stage, c.segment_id FROM errors e JOIN checkpoints c "
                         "ON c.id=e.checkpoint_id WHERE c.video_id=? ORDER BY e.id", (video_id,))

    def artifacts_for(self, ckpt_id):
        return self._all("SELECT * FROM artifacts WHERE checkpoint_id=?", (ckpt_id,))

    def force_retry(self, segment_id, stage=None) -> int:
        """Dead-letter re-drive: FAILED -> PENDING with retry budget reset."""
        with self.tx() as c:
            q = "UPDATE checkpoints SET status='PENDING', retry_count=0, error_message=NULL " \
                "WHERE segment_id=? AND status='FAILED'"
            a = [segment_id]
            if stage:
                q += " AND stage=?"; a.append(stage)
            return c.execute(q, a).rowcount
