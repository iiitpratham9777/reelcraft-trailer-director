"""Global ranking + trailer planning. Deterministic: same inputs -> byte-identical plan."""
from __future__ import annotations

import math

import numpy as np

from .config import Config
from .errors import SchemaValidationError


def _minmax(vals: list[float]) -> list[float]:
    lo, hi = min(vals), max(vals)
    return [0.5] * len(vals) if hi - lo < 1e-9 else [(v - lo) / (hi - lo) for v in vals]


def _gauss(x, mu, sigma):
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


def rank(segments: list[dict], feats: dict[str, dict], video_duration: float,
         cfg: Config) -> list[dict]:
    """Per-segment base score (everything except diversity, which is a set property)."""
    segs = sorted(segments, key=lambda s: s["segment_id"])
    ids = [s["segment_id"] for s in segs]
    F = [feats[i] for i in ids]
    E = np.array([f["embedding"] for f in F])
    if all("semantic_relevance" in f for f in F):
        sem = [f["semantic_relevance"] for f in F]
    else:   # heuristic backend: representativeness = similarity to the video's centroid
        c = E.mean(0); c /= np.linalg.norm(c) + 1e-9
        sem = _minmax([float(e @ (c)) / (np.linalg.norm(e) + 1e-9) for e in E])
    vq = _minmax([f["visual_quality"] for f in F])
    act = _minmax([f["action_intensity"] for f in F])
    aes = _minmax([f["aesthetic_score"] for f in F])
    W = cfg.weights
    out = []
    for i, s in enumerate(segs):
        mid = (s["start_s"] + s["end_s"]) / 2 / max(video_duration, 1e-6)
        pos = max(_gauss(mid, 0.78, 0.15), 0.6 * _gauss(mid, 0.06, 0.05))   # climax + hook zones
        temporal = 0.6 * pos + 0.4 * F[i]["loudness_peak"]
        base = (W["semantic_relevance"] * sem[i] + W["visual_quality"] * vq[i]
                + W["action_intensity"] * act[i] + W["aesthetic_score"] * aes[i]
                + W["temporal_importance"] * temporal)
        out.append({
            "segment_id": ids[i], "start_s": s["start_s"], "end_s": s["end_s"],
            "peak_offset_s": F[i]["peak_offset_s"],
            "scores": {"semantic_relevance": sem[i], "visual_quality": vq[i],
                       "action_intensity": act[i], "aesthetic_score": aes[i],
                       "temporal_importance": temporal},
            "base_score": base, "embedding": F[i]["embedding"],
        })
    return sorted(out, key=lambda c: (-c["base_score"], c["segment_id"]))


def select(cands: list[dict], cfg: Config) -> tuple[list[dict], float]:
    """Greedy set selection. FinalScore = base + w_div * (1 - max cosine to already chosen)."""
    elig = [c for c in cands if c["end_s"] - c["start_s"] >= cfg.min_clip_s]
    clip_len = lambda c: min(cfg.max_clip_s, c["end_s"] - c["start_s"])
    target = min(cfg.target_duration_s, sum(clip_len(c) for c in elig))
    wdiv = cfg.weights["diversity"]
    chosen, pool, total = [], list(elig), 0.0
    while pool and len(chosen) < cfg.max_segments and total < target - 1e-6:
        def final(c):
            if not chosen:
                div = 1.0
            else:
                div = 1.0 - max(float(np.dot(c["embedding"], k["embedding"])) for k in chosen)
            return c["base_score"] + wdiv * max(0.0, div), div
        best = max(pool, key=lambda c: (round(final(c)[0], 12), [-ord(ch) for ch in c["segment_id"]]))
        f, div = final(best)
        pool.remove(best)
        chosen.append({**best, "diversity": div, "final": f, "clip_duration_s": clip_len(best)})
        total += clip_len(best)
    # trim to the exact target: shave the least-valuable (last-picked) clips first
    while chosen and total > target + 1e-6:
        last, excess = chosen[-1], total - target
        new = last["clip_duration_s"] - excess
        if new >= cfg.min_clip_s:
            last["clip_duration_s"] = new; total = target
        else:
            total -= last["clip_duration_s"]; chosen.pop()
    return chosen, target


def order(chosen: list[dict]) -> list[str]:
    """Hook -> chronological build -> climax -> button."""
    if len(chosen) <= 2:
        return [c["segment_id"] for c in sorted(chosen, key=lambda c: c["start_s"])]
    chrono = sorted(chosen, key=lambda c: c["start_s"])
    first_half = [c for c in chrono if c["start_s"] <= chrono[-1]["start_s"] / 2] or chrono
    hook = max(first_half, key=lambda c: (c["final"], c["segment_id"]))
    rest = [c for c in chrono if c is not hook]
    if len(rest) >= 3:
        climax = max(rest[:-1], key=lambda c: (c["scores"]["action_intensity"], c["segment_id"]))
        rest.remove(climax)
        seq = [hook, *rest[:-1], climax, rest[-1]]
    else:
        seq = [hook, *rest]
    return [c["segment_id"] for c in seq]


def build_plan(cands: list[dict], video_id: str, video_duration: float, cfg: Config) -> dict:
    chosen, target = select(cands, cfg)
    seq = order(chosen)
    by = {c["segment_id"]: c for c in chosen}
    sel = []
    for sid in seq:
        c = by[sid]
        seg_len = c["end_s"] - c["start_s"]
        d = c["clip_duration_s"]
        off = min(max(c["peak_offset_s"] - d / 2, 0.0), max(seg_len - d, 0.0))
        sc = {k: round(v, 4) for k, v in c["scores"].items()}
        sc.update(diversity=round(c["diversity"], 4), final=round(c["final"], 4))
        sel.append({
            "segment_id": sid, "start_s": round(c["start_s"], 4), "end_s": round(c["end_s"], 4),
            "clip_offset_s": round(off, 3), "clip_duration_s": round(d, 3), "scores": sc,
            "reasoning": (f"final={sc['final']:.2f}; strongest signal="
                          f"{max(('semantic_relevance','visual_quality','action_intensity','aesthetic_score','temporal_importance'), key=lambda k: sc[k])}"
                          f"; diversity vs earlier picks={sc['diversity']:.2f}"),
        })
    return {
        "video_id": video_id, "pipeline_version": cfg.pipeline_version,
        "target_duration_s": round(target, 3),
        "total_duration_s": round(sum(s["clip_duration_s"] for s in sel), 3),
        "selected_segments": sel, "ordering": seq,
        "mean_final_score": round(float(np.mean([s["scores"]["final"] for s in sel])), 4) if sel else 0.0,
        "structure": "hook -> build (chronological) -> climax (max action) -> button",
    }


def validate_plan(plan: dict, n_eligible: int, cfg: Config) -> None:
    sel, ids = plan.get("selected_segments", []), [s["segment_id"] for s in plan.get("selected_segments", [])]
    need = min(cfg.min_segments, n_eligible)
    if len(sel) < need:
        raise SchemaValidationError(f"plan has {len(sel)} segments, need >= {need}")
    if len(set(ids)) != len(ids):
        raise SchemaValidationError("duplicate segment in plan")
    if sorted(plan.get("ordering", [])) != sorted(ids):
        raise SchemaValidationError("ordering is not a permutation of selected segments")
    total = sum(s["clip_duration_s"] for s in sel)
    tgt = plan["target_duration_s"]
    if tgt <= 0 or abs(total - tgt) > cfg.duration_tolerance * tgt:
        raise SchemaValidationError(f"plan duration {total:.2f}s outside ±{cfg.duration_tolerance:.0%} of {tgt:.2f}s")
    for s in sel:
        if s["clip_offset_s"] < 0 or s["clip_offset_s"] + s["clip_duration_s"] > s["end_s"] - s["start_s"] + 1e-3:
            raise SchemaValidationError(f"clip window outside segment {s['segment_id']}")
