"""Concrete stages. Segment-scoped: extract, analyze, render. Video-scoped: the rest."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import planner
from .errors import CorruptVideoError, FatalError, SchemaValidationError, UnsupportedCodecError
from .features import analyze_clip
from .ids import SegmentKey
from .media import (atomic_write_json, atomic_write_text, decode_check, ffmpeg_to, probe,
                    tail_decodes, valid_video)
from .stage import Ctx, Stage


def _load(path) -> dict:
    return json.loads(Path(path).read_text())


def _hist(frame):
    f = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([f], [0, 1], None, [16, 4], [0, 180, 0, 256])
    return cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1)


class IngestStage(Stage):
    name = "ingest"
    def extra_fingerprint(self, ctx): return ctx.video["checksum"]
    def output_path(self, ctx): return ctx.root / "ingest" / "probe.json"
    def validate_input(self, ctx):
        if not Path(ctx.video["source_path"]).exists():
            raise CorruptVideoError(f"source missing: {ctx.video['source_path']}")
    def run(self, ctx):
        meta = probe(ctx.video["source_path"])           # raises CorruptVideoError
        if meta["video_codec"] in (None, "unknown"):
            raise UnsupportedCodecError("unknown video codec")
        if not tail_decodes(ctx.video["source_path"]):
            raise CorruptVideoError("video body is truncated or corrupt (tail does not decode)")
        ctx.store.upsert_video(ctx.video_id, ctx.video["source_path"], ctx.video["checksum"],
                               **{k: meta[k] for k in ("duration_s", "fps", "width", "height")})
        return atomic_write_json(self.output_path(ctx), {**meta, "checksum": ctx.video["checksum"]})
    def validate_output(self, path, ctx):
        m = _load(path)
        if m["duration_s"] <= 0 or m["fps"] <= 0:
            raise SchemaValidationError("bad probe output")


class DetectStage(Stage):
    name = "detect"
    config_keys = ("detect_threshold", "detect_sample_fps", "min_scene_s", "max_scene_s")
    def upstream(self, ctx): return [("ingest", "")]
    def output_path(self, ctx): return ctx.root / "detect" / "manifest.json"

    def run(self, ctx):
        cfg, meta = ctx.cfg, _load(IngestStage().output_path(ctx))
        fps = meta["fps"]
        cap = cv2.VideoCapture(ctx.video["source_path"])
        if not cap.isOpened():
            raise CorruptVideoError("cannot open video for scene detection")
        step = max(1, round(fps / cfg.detect_sample_fps))
        cuts, prev, i = [0], None, 0
        while cap.grab():
            if i % step == 0:
                ok, fr = cap.retrieve()
                if ok:
                    h = _hist(fr)
                    if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > cfg.detect_threshold:
                        cuts.append(i)
                    prev = h
            i += 1
        cap.release()
        n = i
        expected = meta["duration_s"] * fps
        if n < 2 or n < 0.9 * expected:
            raise CorruptVideoError(f"truncated/corrupt video: decoded {n} of ~{expected:.0f} frames")
        bounds = self._enforce_lengths(cuts + [n], fps, cfg)
        segs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            sid = SegmentKey(ctx.video_id, a, b, cfg.pipeline_version).segment_id()
            segs.append({"segment_id": sid, "video_id": ctx.video_id, "frame_start": a,
                         "frame_end": b, "start_s": a / fps, "end_s": b / fps,
                         "pipeline_version": cfg.pipeline_version})
        ctx.store.upsert_segments(segs)
        return atomic_write_json(self.output_path(ctx),
                                 {"fps": fps, "total_frames": n, "segments": segs})

    @staticmethod
    def _enforce_lengths(bounds, fps, cfg):
        """Drop cuts that would create scenes < min_scene_s; split scenes > max_scene_s evenly."""
        min_f, max_f = max(1, int(cfg.min_scene_s * fps)), max(1, int(cfg.max_scene_s * fps))
        b = sorted(set(bounds))
        end, kept = b[-1], [b[0]]
        for x in b[1:-1]:
            if x - kept[-1] >= min_f and end - x >= min_f:
                kept.append(x)
        kept.append(end)
        out = [kept[0]]
        for a, z in zip(kept[:-1], kept[1:]):
            span = z - a
            parts = max(1, int(np.ceil(span / max_f)))
            out.extend(a + round(span * k / parts) for k in range(1, parts + 1))
        return out

    def validate_output(self, path, ctx):
        m = _load(path)
        segs = m["segments"]
        if not segs or segs[0]["frame_start"] != 0 or segs[-1]["frame_end"] != m["total_frames"]:
            raise SchemaValidationError("segments do not cover the video")
        for a, b in zip(segs[:-1], segs[1:]):
            if a["frame_end"] != b["frame_start"]:
                raise SchemaValidationError("gap/overlap between segments")


class ExtractStage(Stage):
    name, scope = "extract", "segment"
    def output_path(self, ctx): return ctx.seg_dir / "extract" / "clip.mp4"
    def run(self, ctx):
        out, s = self.output_path(ctx), ctx.segment
        dur = s["end_s"] - s["start_s"]
        if valid_video(out, expect_duration=dur):          # fast path: already on disk & valid
            return out
        ffmpeg_to(out, ["-ss", f"{s['start_s']:.6f}", "-i", ctx.video["source_path"],
                        "-t", f"{dur:.6f}", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                        "-threads", "2", "-movflags", "+faststart"])
        return out
    def validate_output(self, path, ctx):
        s = ctx.segment
        if not valid_video(path, expect_duration=s["end_s"] - s["start_s"], tol=0.35):
            raise SchemaValidationError(f"extracted clip invalid or wrong length: {path}")


class AnalyzeStage(Stage):
    name, scope = "analyze", "segment"
    config_keys = ("backend", "logline", "n_keyframes", "flow_width")
    model_version = "heuristic-v1|clip-vit-b32-optional"
    def upstream(self, ctx): return [("extract", ctx.segment_id)]
    def output_path(self, ctx): return ctx.seg_dir / "analysis" / "features.json"
    def run(self, ctx):
        clip = ctx.store.get(ctx.video_id, ctx.segment_id, "extract", ctx.cfg.pipeline_version)["output_path"]
        f = analyze_clip(Path(clip), n_keyframes=ctx.cfg.n_keyframes, flow_width=ctx.cfg.flow_width,
                         backend=ctx.cfg.backend, logline=ctx.cfg.logline)
        return atomic_write_json(self.output_path(ctx), f)
    def validate_output(self, path, ctx):
        f = _load(path)
        for k in ("visual_quality", "action_intensity", "aesthetic_score", "loudness_peak"):
            if not (0.0 <= f[k] <= 1.0) or f[k] != f[k]:
                raise SchemaValidationError(f"feature {k} out of range: {f[k]}")
        if not f["embedding"] or not np.isfinite(f["embedding"]).all():
            raise SchemaValidationError("bad embedding")


class RankStage(Stage):
    name = "rank"
    config_keys = ("weights", "min_clip_s", "backend")
    def upstream(self, ctx): return [("analyze", sid) for sid in ctx.extra["analyzed_ids"]]
    def output_path(self, ctx): return ctx.root / "rank" / "candidates.json"
    def run(self, ctx):
        manifest = _load(DetectStage().output_path(ctx))
        ids = set(ctx.extra["analyzed_ids"])
        segs = [s for s in manifest["segments"] if s["segment_id"] in ids]
        feats = {}
        for sid in ids:
            row = ctx.store.get(ctx.video_id, sid, "analyze", ctx.cfg.pipeline_version)
            feats[sid] = _load(row["output_path"])
        dur = ctx.video["duration_s"]
        cands = planner.rank(segs, feats, dur, ctx.cfg)
        return atomic_write_json(self.output_path(ctx), {"video_id": ctx.video_id, "candidates": cands})
    def validate_output(self, path, ctx):
        c = _load(path)["candidates"]
        if len(c) != len(ctx.extra["analyzed_ids"]):
            raise SchemaValidationError("candidate count mismatch")


class PlanStage(Stage):
    name = "plan"
    config_keys = ("weights", "target_duration_s", "min_clip_s", "max_clip_s", "min_segments",
                   "max_segments", "duration_tolerance")
    def upstream(self, ctx): return [("rank", "")]
    def output_path(self, ctx): return ctx.root / "plan" / "plan.json"
    def run(self, ctx):
        cands = _load(RankStage().output_path(ctx))["candidates"]
        plan = planner.build_plan(cands, ctx.video_id, ctx.video["duration_s"], ctx.cfg)
        return atomic_write_json(self.output_path(ctx), plan)
    def validate_output(self, path, ctx):
        n_elig = sum(1 for c in _load(RankStage().output_path(ctx))["candidates"]
                     if c["end_s"] - c["start_s"] >= ctx.cfg.min_clip_s)
        planner.validate_plan(_load(path), n_elig, ctx.cfg)


class RenderStage(Stage):
    """Trim the planned window out of the extracted clip, normalise spec, add fades."""
    name, scope = "render", "segment"
    config_keys = ("out_width", "out_height", "out_fps", "fade_s")
    def upstream(self, ctx): return [("extract", ctx.segment_id)]
    def extra_fingerprint(self, ctx):
        c = ctx.extra["clip"]; return f"{c['clip_offset_s']}:{c['clip_duration_s']}"
    def output_path(self, ctx): return ctx.seg_dir / "render" / "clip.mp4"
    def run(self, ctx):
        cfg, c = ctx.cfg, ctx.extra["clip"]
        src = ctx.store.get(ctx.video_id, ctx.segment_id, "extract", cfg.pipeline_version)["output_path"]
        d, f = c["clip_duration_s"], min(cfg.fade_s, c["clip_duration_s"] / 4)
        W, H = cfg.out_width, cfg.out_height
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
              f"setsar=1,fps={cfg.out_fps},format=yuv420p,fade=t=in:st=0:d={f:.3f},"
              f"fade=t=out:st={d - f:.3f}:d={f:.3f}")
        af = f"aresample=44100,aformat=channel_layouts=stereo,afade=t=in:st=0:d={f:.3f},afade=t=out:st={d - f:.3f}:d={f:.3f}"
        has_audio = probe(src)["has_audio"]
        args = ["-ss", f"{c['clip_offset_s']:.3f}", "-i", src]
        if not has_audio:      # keep every clip's stream layout identical so concat can stream-copy
            args += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-map", "0:v", "-map", "1:a",
                     "-af", af]
        else:
            args += ["-map", "0:v", "-map", "0:a", "-af", af]
        args += ["-t", f"{d:.3f}", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-threads", "2",
                 "-movflags", "+faststart"]
        out = self.output_path(ctx)
        ffmpeg_to(out, args)
        return out
    def validate_output(self, path, ctx):
        if not valid_video(path, expect_duration=ctx.extra["clip"]["clip_duration_s"], tol=0.3):
            raise SchemaValidationError(f"rendered clip invalid: {path}")


class AssembleStage(Stage):
    name = "assemble"
    config_keys = ()
    def upstream(self, ctx):
        return [("plan", "")] + [("render", sid) for sid in ctx.extra["order"]]
    def output_path(self, ctx): return ctx.root / "final" / "trailer.mp4"
    def run(self, ctx):
        lst = ctx.root / "final" / "concat.txt"
        lines = []
        for sid in ctx.extra["order"]:
            p = ctx.store.get(ctx.video_id, sid, "render", ctx.cfg.pipeline_version)["output_path"]
            lines.append(f"file '{Path(p).resolve()}'")
        atomic_write_text(lst, "\n".join(lines) + "\n")
        out = self.output_path(ctx)
        ffmpeg_to(out, ["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        "-movflags", "+faststart"])
        return out
    def validate_output(self, path, ctx):
        if not valid_video(path):
            raise SchemaValidationError("assembled trailer unreadable")


class FinalValidateStage(Stage):
    name = "validate"
    config_keys = ("duration_tolerance",)
    def upstream(self, ctx): return [("assemble", ""), ("plan", "")]
    def output_path(self, ctx): return ctx.root / "final" / "trailer_validate.json"
    def run(self, ctx):
        trailer = AssembleStage().output_path(ctx)
        plan = _load(PlanStage().output_path(ctx))
        meta, problems = probe(trailer), []
        cfg = ctx.cfg
        if meta["video_codec"] != "h264": problems.append(f"codec={meta['video_codec']}")
        if not meta["has_audio"]: problems.append("no audio stream")
        if (meta["width"], meta["height"]) != (cfg.out_width, cfg.out_height):
            problems.append(f"resolution={meta['width']}x{meta['height']}")
        tol = cfg.duration_tolerance * plan["total_duration_s"] + 0.35  # + AAC priming slack
        if abs(meta["duration_s"] - plan["total_duration_s"]) > tol:
            problems.append(f"duration {meta['duration_s']:.2f}s vs planned {plan['total_duration_s']:.2f}s")
        dec = decode_check(trailer)
        if dec: problems.append(f"decode errors: {dec[:200]}")
        report = {"passed": not problems, "problems": problems, "probe": meta,
                  "planned_duration_s": plan["total_duration_s"], "segments": len(plan["ordering"])}
        atomic_write_json(self.output_path(ctx), report)
        if problems:
            raise FatalError("final validation failed: " + "; ".join(problems))
        return self.output_path(ctx)
    def validate_output(self, path, ctx):
        if not _load(path)["passed"]:
            raise SchemaValidationError("validation report not passed")
