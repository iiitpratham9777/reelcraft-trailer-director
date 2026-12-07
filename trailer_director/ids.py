"""Deterministic IDs: pure functions, no coordination, stable across restarts."""
import hashlib
from dataclasses import dataclass
from pathlib import Path


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def video_id_for(checksum: str) -> str:
    """Content-addressed: stable across renames/moves, changes iff bytes change."""
    return "vid_" + hashlib.sha256(checksum.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class SegmentKey:
    video_id: str
    frame_start: int
    frame_end: int            # exclusive
    pipeline_version: str

    def segment_id(self) -> str:
        # Frame indices (ints) instead of float seconds: no drift between runs.
        return (f"{self.video_id}_seg_{self.frame_start:06d}_{self.frame_end:06d}"
                f"_v{self.pipeline_version}")
