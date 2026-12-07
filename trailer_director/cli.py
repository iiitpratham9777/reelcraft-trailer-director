import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Config
from .pipeline import Pipeline
from .storyboard import StoryboardConfig, build_storyboard, save_storyboard


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="trailer_director")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process a video (idempotent; re-running resumes)")
    r.add_argument("video"); r.add_argument("--out", default="outputs")
    r.add_argument("--target", type=float, default=30.0, help="trailer length, seconds")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--logline", default=Config.logline)
    r.add_argument("--backend", choices=["heuristic", "clip"], default="heuristic")
    r.add_argument("-v", "--verbose", action="store_true")
    s = sub.add_parser("status"); s.add_argument("video_id"); s.add_argument("--out", default="outputs")
    t = sub.add_parser("retry", help="re-drive a dead-lettered segment")
    t.add_argument("segment_id"); t.add_argument("--out", default="outputs")
    b = sub.add_parser("storyboard", help="create a storyboard from a screenplay or SRT subtitles")
    b.add_argument("source", help="scene-formatted .txt/.md screenplay or .srt subtitles")
    b.add_argument("--format", choices=["auto", "script", "srt"], default="auto")
    b.add_argument("--out", default="outputs", help="base output directory")
    b.add_argument("--target", type=float, default=60.0, help="total storyboard length, seconds")
    b.add_argument("--title-card", type=float, default=5.0, help="ending title card length, seconds")
    b.add_argument("--scenes", type=int, default=7, help="maximum source scenes to select")
    b.add_argument("--srt-window", type=int, default=90, help="group SRT captions into this many seconds")
    b.add_argument("--title", help="override the title from the script")
    b.add_argument("--genre", help="override the genre from the script")
    b.add_argument("--logline", help="override the logline from the script")
    b.add_argument("--characters", help="optional JSON mapping character names to weights")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if getattr(a, "verbose", False) else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "run":
        p = Pipeline(Config(workdir=a.out, target_duration_s=a.target, workers=a.workers,
                            logline=a.logline, backend=a.backend))
        print(json.dumps(p.run(a.video), indent=2))
    elif a.cmd == "status":
        p = Pipeline(Config(workdir=a.out))
        print(json.dumps({"summary": p.store.summary(a.video_id),
                          "errors": [{k: e[k] for k in ("stage", "segment_id", "error_class", "message")}
                                     for e in p.store.errors_for(a.video_id)]}, indent=2))
    elif a.cmd == "retry":
        p = Pipeline(Config(workdir=a.out))
        print(f"re-queued {p.store.force_retry(a.segment_id)} checkpoint(s); run again to resume")
    else:
        source = Path(a.source)
        if not source.is_file():
            raise SystemExit(f"storyboard input not found: {source}")
        input_format = a.format
        if input_format == "auto":
            input_format = "srt" if source.suffix.lower() == ".srt" else "script"
        character_weights = None
        if a.characters:
            character_weights = json.loads(Path(a.characters).read_text(encoding="utf-8-sig"))
            if not isinstance(character_weights, dict):
                raise SystemExit("--characters must point to a JSON object")
        cfg = StoryboardConfig(
            target_duration_s=a.target,
            title_card_s=a.title_card,
            n_scenes=a.scenes,
            srt_window_s=a.srt_window,
        )
        result = build_storyboard(
            source.read_text(encoding="utf-8-sig"),
            input_format=input_format,
            title=a.title or (source.stem if input_format == "srt" else None),
            genre=a.genre,
            logline=a.logline,
            character_weights=character_weights,
            cfg=cfg,
        )
        output_dir = Path(a.out) / "storyboards" / source.stem
        paths = save_storyboard(result, output_dir)
        print(json.dumps({
            "input": str(source.resolve()),
            "input_format": input_format,
            "title": result["meta"]["title"],
            "source_scenes": result["meta"]["n_source_scenes"],
            "selected_scenes": result["meta"]["n_clips"],
            "duration_s": result["meta"]["actual_duration_s"],
            "validation_passed": result["validation"]["passed"],
            "warnings": result["validation"]["warnings"],
            "outputs": paths,
        }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
