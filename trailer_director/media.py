"""ffmpeg/ffprobe wrappers + atomic file helpers."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .errors import CorruptVideoError, RetryableError, FatalError


def run(cmd: list[str], timeout: float = 600) -> subprocess.CompletedProcess:
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RetryableError(f"timeout running {cmd[0]}") from e
    if p.returncode < 0:      # killed by signal (OOM-killer etc.) -> transient
        raise RetryableError(f"{cmd[0]} killed by signal {-p.returncode}")
    return p


def probe(path) -> dict:
    p = run(["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(path)], timeout=60)
    if p.returncode != 0:
        raise CorruptVideoError(f"ffprobe failed for {path}: {p.stderr.decode(errors='replace')[:200]}")
    info = json.loads(p.stdout or b"{}")
    vs = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not vs:
        raise CorruptVideoError(f"no video stream in {path}")
    v = vs[0]
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    dur = float(info.get("format", {}).get("duration") or v.get("duration") or 0)
    if fps <= 0 or dur <= 0:
        raise CorruptVideoError(f"invalid fps/duration in {path} (fps={fps}, dur={dur})")
    return {
        "duration_s": dur, "fps": fps,
        "width": int(v["width"]), "height": int(v["height"]),
        "video_codec": v.get("codec_name"),
        "has_audio": any(s.get("codec_type") == "audio" for s in info["streams"]),
        "size_bytes": int(info.get("format", {}).get("size") or 0),
    }


def valid_video(path, expect_duration: float | None = None, tol: float = 0.25) -> bool:
    try:
        if not Path(path).exists() or Path(path).stat().st_size == 0:
            return False
        meta = probe(path)
    except (FatalError, RetryableError):
        return False
    if expect_duration is not None:
        return abs(meta["duration_s"] - expect_duration) <= max(tol, 0.05 * expect_duration)
    return True


def tail_decodes(path) -> bool:
    """Header-only probing cannot see a truncated body. Decode the last second to prove the data exists."""
    p = run(["ffmpeg", "-v", "error", "-sseof", "-1", "-i", str(path), "-map", "0:v:0",
             "-f", "framemd5", "-"], timeout=120)
    frames = [l for l in p.stdout.decode(errors="replace").splitlines() if l and not l.startswith("#")]
    return p.returncode == 0 and len(frames) > 0 and not p.stderr.strip()


def decode_check(path) -> str:
    """Full decode pass; returns '' when clean, else the decoder's complaints."""
    p = run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], timeout=900)
    return p.stderr.decode(errors="replace").strip() if p.returncode == 0 else \
        (p.stderr.decode(errors="replace").strip() or "decode failed")


def ffmpeg_to(out: Path, args: list[str], timeout: float = 900) -> None:
    """Run ffmpeg writing to <out>.part.mp4, then atomically rename."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    tmp.unlink(missing_ok=True)
    p = run(["ffmpeg", "-y", "-v", "error", *args, str(tmp)], timeout=timeout)
    if p.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise FatalError(f"ffmpeg failed: {p.stderr.decode(errors='replace')[-400:]}")
    fsync_path(tmp)
    os.replace(tmp, out)


def audio_rms_db(path, sr: int = 8000) -> np.ndarray:
    """Per-100ms RMS in dBFS; empty array if no audio."""
    p = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
             "-ar", str(sr), "-f", "s16le", "-"], timeout=300)
    if p.returncode != 0 or not p.stdout:
        return np.array([])
    x = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    w = sr // 10
    n = len(x) // w
    if n == 0:
        return np.array([])
    rms = np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms)


def fsync_path(path) -> None:
    # Windows rejects fsync on a read-only descriptor; POSIX permits it.
    fd = os.open(path, os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_write_json(path: Path, obj) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True))
