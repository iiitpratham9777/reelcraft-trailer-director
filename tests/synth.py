"""Build a deterministic multi-scene test video with audio using ffmpeg lavfi sources."""
import subprocess
from pathlib import Path

SOURCES = [
    "testsrc2=size=320x240:rate=24",
    "color=c=0x8b0000:size=320x240:rate=24",
    "mandelbrot=size=320x240:rate=24",
    "smptebars=size=320x240:rate=24",
    "gradients=size=320x240:rate=24:speed=0.05",
    "color=c=0x003060:size=320x240:rate=24",
    "rgbtestsrc=size=320x240:rate=24",
    "cellauto=size=320x240:rate=24",
    "life=size=320x240:rate=24:mold=10:ratio=0.1:death_color=#000000:life_color=#00ff00",
    "color=c=0xe0e020:size=320x240:rate=24",
]


def make_video(path: Path, scenes: int = 8, scene_s: float = 3.0, audio: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for i in range(scenes):
        cmd += ["-f", "lavfi", "-t", str(scene_s), "-i", SOURCES[i % len(SOURCES)]]
        if audio:
            cmd += ["-f", "lavfi", "-t", str(scene_s), "-i",
                    f"sine=frequency={220 + 90 * i}:sample_rate=44100"]
    n = 2 if audio else 1
    fc = "".join(f"[{i * n}:v]" + (f"[{i * n + 1}:a]" if audio else "") for i in range(scenes))
    fc += f"concat=n={scenes}:v=1:a={1 if audio else 0}[v]" + ("[a]" if audio else "")
    cmd += ["-filter_complex", fc, "-map", "[v]"] + (["-map", "[a]"] if audio else [])
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    subprocess.run(cmd, check=True)
    return path
