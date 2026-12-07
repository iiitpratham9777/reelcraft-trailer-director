"""Per-segment content analysis. Pure functions of (clip file, config)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .errors import CorruptVideoError, FatalError, ModelLoadError
from .media import audio_rms_db, probe

cv2.setNumThreads(1)  # we parallelise across segments, not inside OpenCV


def _read_frames(path: Path, flow_w: int, kf_w: int, n_kf: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise CorruptVideoError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    small, full = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        small.append(cv2.cvtColor(cv2.resize(f, (flow_w, max(8, int(h * flow_w / w)))),
                                  cv2.COLOR_BGR2GRAY))
        full.append(cv2.resize(f, (kf_w, max(8, int(h * kf_w / w)))))
    cap.release()
    if len(small) < 2:
        raise CorruptVideoError(f"{path} has <2 decodable frames")
    idx = np.unique(np.linspace(0, len(full) - 1, min(n_kf, len(full))).round().astype(int))
    return fps, small, [full[i] for i in idx]


def _action(small, fps):
    mags, diffs = [], []
    for a, b in zip(small[:-1], small[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 15, 2, 5, 1.1, 0)
        mags.append(float(np.linalg.norm(flow, axis=2).mean()))
        diffs.append(float(np.abs(a.astype(np.float32) - b).mean() / 255.0))
    mags, diffs = np.array(mags), np.array(diffs)
    flow_s = 1 - math.exp(-mags.mean() / 1.5)
    diff_s = 1 - math.exp(-diffs.mean() * 20)
    score = 0.7 * flow_s + 0.3 * diff_s
    k = max(1, int(round(fps * 0.5)))                       # 0.5s smoothing window
    sm = np.convolve(mags, np.ones(k) / k, mode="same")
    peak_t = float(np.argmax(sm) / fps)                      # most energetic moment
    return float(score), peak_t


def _quality_and_aesthetic(frames):
    sharp, expo, contrast, color = [], [], [], []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sharp.append(1 - math.exp(-cv2.Laplacian(g, cv2.CV_64F).var() / 150.0))
        m = g.mean() / 255.0
        expo.append(1 - min(1.0, abs(m - 0.5) / 0.5) ** 2)    # penalise crushed/blown frames
        contrast.append(min(1.0, g.std() / 64.0))
        b, gg, r = [c.astype(np.float32) for c in cv2.split(f)]
        rg, yb = r - gg, 0.5 * (r + gg) - b
        c = math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean())
        color.append(1 - math.exp(-c / 60.0))                 # Hasler-Suesstrunk colorfulness
    s, e, c, col = (float(np.mean(x)) for x in (sharp, expo, contrast, color))
    visual_quality = 0.60 * s + 0.25 * e + 0.15 * c
    aesthetic = 0.45 * col + 0.30 * e + 0.25 * c   # cheap proxy; swap in NIMA if available
    return visual_quality, aesthetic


def _heuristic_embedding(frames) -> np.ndarray:
    embs = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        h /= h.sum() + 1e-9
        thumb = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (8, 8)).flatten() / 255.0
        embs.append(np.concatenate([h, thumb * 0.5]))
    v = np.mean(embs, axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


_clip_cache: dict = {}


def _clip_embed(frames, logline) -> tuple[np.ndarray, float]:
    """Optional backend (pip install open_clip_torch torch). Not exercised in the test suite."""
    try:
        import open_clip, torch  # noqa: E401
        from PIL import Image
    except ImportError as e:
        raise FatalError("backend='clip' needs open_clip_torch, torch, pillow") from e
    try:
        if "m" not in _clip_cache:
            m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            _clip_cache.update(m=m.eval(), pre=pre, tok=open_clip.get_tokenizer("ViT-B-32"))
    except Exception as e:  # download/IO problems are transient
        raise ModelLoadError(str(e)) from e
    m, pre, tok = _clip_cache["m"], _clip_cache["pre"], _clip_cache["tok"]
    with torch.no_grad():
        imgs = torch.stack([pre(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames])
        ie = m.encode_image(imgs); ie = (ie / ie.norm(dim=-1, keepdim=True)).mean(0)
        te = m.encode_text(tok([logline])); te = (te / te.norm(dim=-1, keepdim=True))[0]
        ie = ie / ie.norm()
        sim = float((ie @ te).item())
    return ie.numpy(), float(np.clip((sim - 0.15) / 0.20, 0, 1))   # CLIP sims live in ~[.15,.35]


def analyze_clip(path: Path, *, n_keyframes: int, flow_width: int,
                 backend: str = "heuristic", logline: str = "") -> dict:
    fps, small, frames = _read_frames(path, flow_width, 320, n_keyframes)
    action, peak_t = _action(small, fps)
    vq, aes = _quality_and_aesthetic(frames)
    out = {"action_intensity": action, "peak_offset_s": peak_t,
           "visual_quality": float(vq), "aesthetic_score": float(aes),
           "n_frames": len(small), "backend": backend}
    if backend == "clip":
        emb, sem = _clip_embed(frames, logline)
        out["semantic_relevance"] = sem
    else:
        emb = _heuristic_embedding(frames)
    out["embedding"] = [round(float(x), 6) for x in emb]

    db = audio_rms_db(path)
    if db.size:
        out["loudness_mean"] = float(np.clip((db.mean() + 50) / 40, 0, 1))
        out["loudness_peak"] = float(np.clip((np.percentile(db, 95) + 50) / 40, 0, 1))
    else:
        out["loudness_mean"] = out["loudness_peak"] = 0.0
    return out
