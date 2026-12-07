"""Script/SRT analysis that produces an editor-facing trailer storyboard.

This is the text-input companion to the video-to-video pipeline. It does not
render video; it creates a spoiler-aware edit plan with source timecodes,
pacing, dialogue hooks, and music/SFX cues.
"""
from __future__ import annotations

import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path


DEFAULT_WEIGHTS = {
    "suspense": 0.30,
    "action": 0.25,
    "emotion": 0.25,
    "character": 0.10,
    "quotability": 0.10,
}

LEXICONS = {
    "suspense": [
        "chup", "andhera", "dark", "whisper", "footstep", "parchhai", "shadow", "raaz",
        "secret", "gayab", "missing", "khabar", "darr", "fear", "scream", "cheekh",
        "hidden", "khauf", "wapas nahi", "mat jaana", "koi hai", "sannata", "darwaza",
        "dafan", "ghoor", "neev", "chargraata", "bujh", "mystery", "unknown",
    ],
    "emotion": [
        "promise", "aansu", "aansuon", "tears", "cry", "gale", "hug", "maaf", "sorry",
        "pyaar", "love", "yaad", "behen", "bhaiya", "sister", "dil", "saath", "photo",
        "handwriting", "bulaya", "emotional", "miss you", "family", "mother", "father",
    ],
    "action": [
        "bhaag", "bhaagna", "chase", "gunshot", "fight", "dhamaka", "explosion", "aag",
        "fire", "jump", "crash", "naqaabposh", "maar", "guards", "gir", "zabardast",
        "gaadi", "khai", "attack", "tez", "run", "shoot", "punch", "blast",
    ],
    "spoiler": [
        "asli qaatil", "qaatil", "dies", "mar gaya", "reunion", "burns down", "khatam ho gaya",
        "raakh", "it was me", "the killer is", "finally together", "survives", "revealed",
    ],
}

ACTS = {
    "HOOK": {
        "label": "Cold Open / Hook", "tempo": "slow", "cuts": 1, "cut_len": 5.0, "bpm": 60,
        "camera": "Slow push-in, wide static frames, shallow depth of field",
        "transition": "Slow fade from black",
        "music": "Sparse low drone + distant heartbeat, a single piano note every 4 beats",
    },
    "SETUP": {
        "label": "World & Stakes", "tempo": "medium", "cuts": 2, "cut_len": 3.5, "bpm": 80,
        "camera": "Handheld close-ups, warm-to-cold colour shift",
        "transition": "Cross dissolve",
        "music": "Cello motif enters, soft pulse builds under the dialogue",
    },
    "ESCALATION": {
        "label": "Escalation", "tempo": "building", "cuts": 2, "cut_len": 2.5, "bpm": 100,
        "camera": "Tracking shots, dutch angles, tightening framing",
        "transition": "Hard cut on beat",
        "music": "Rising strings, percussive ticks, and riser FX",
    },
    "MONTAGE": {
        "label": "Climax Montage", "tempo": "fast", "cuts": 3, "cut_len": 1.5, "bpm": 130,
        "camera": "Rapid whip-pans, quick inserts, strobing light",
        "transition": "Smash cut",
        "music": "Full orchestral hits + heavy percussion, braams on every cut",
    },
}

SFX = {
    "suspense": "creaking door, whisper layers, distant footsteps, low rumble",
    "emotion": "soft breath, room tone, faint sob, muffled piano",
    "action": "gunshot crack, rapid footsteps, impact hits, debris",
}

_TIMECODE = r"\d{2}:\d{2}:\d{2}(?:[.,]\d{1,3})?"
_SCENE_RE = re.compile(
    rf"^SCENE\s+(?P<idx>\d+)\s*\|\s*(?P<start>{_TIMECODE})\s*-\s*"
    rf"(?P<end>{_TIMECODE})\s*\|\s*(?P<heading>.+)$",
    re.IGNORECASE,
)
_SRT_TIME_RE = re.compile(
    rf"(?P<start>{_TIMECODE})\s*-->\s*(?P<end>{_TIMECODE})", re.IGNORECASE
)
_META_KEYS = {"TITLE", "GENRE", "LOGLINE", "SETTING"}


@dataclass
class Scene:
    idx: int
    start: float
    end: float
    heading: str
    location: str
    time_of_day: str = ""
    actions: list[str] = field(default_factory=list)
    dialogues: list[tuple[str | None, str]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def text(self) -> str:
        return " ".join(self.actions + [line for _, line in self.dialogues])


@dataclass(frozen=True)
class StoryboardConfig:
    target_duration_s: float = 60.0
    title_card_s: float = 5.0
    n_scenes: int = 7
    srt_window_s: int = 90
    spoiler_tail_fraction: float = 0.85
    spoiler_penalty: float = 0.60
    spoiler_block_threshold: float = 0.70
    diversity_penalty_type: float = 0.12
    diversity_penalty_location: float = 0.08
    peak_bonus: float = 0.15
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def validate(self) -> None:
        if not math.isfinite(self.target_duration_s) or self.target_duration_s <= 0:
            raise ValueError("target duration must be greater than zero")
        if (not math.isfinite(self.title_card_s) or self.title_card_s < 0
                or self.title_card_s >= self.target_duration_s):
            raise ValueError("title card duration must be non-negative and shorter than the target")
        if self.n_scenes < 1:
            raise ValueError("number of scenes must be at least 1")
        if self.srt_window_s < 1:
            raise ValueError("SRT window must be at least 1 second")
        if set(self.weights) != set(DEFAULT_WEIGHTS):
            raise ValueError(f"storyboard weights must have these keys: {', '.join(DEFAULT_WEIGHTS)}")
        if any(not math.isfinite(value) or value < 0 for value in self.weights.values()):
            raise ValueError("storyboard weights must be finite and non-negative")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("storyboard weights must sum to 1.0")
        if not 0 <= self.spoiler_tail_fraction <= 1:
            raise ValueError("spoiler tail fraction must be between 0 and 1")
        if not 0 <= self.spoiler_block_threshold <= 1:
            raise ValueError("spoiler block threshold must be between 0 and 1")
        if min(self.spoiler_penalty, self.diversity_penalty_type, self.diversity_penalty_location) < 0:
            raise ValueError("score penalties must be non-negative")


def parse_timecode(value: str) -> float:
    """Parse HH:MM:SS[.mmm] or MM:SS[.mmm] into seconds."""
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
    elif len(parts) == 2:
        hours, minutes, seconds = 0, int(parts[0]), float(parts[1])
    else:
        raise ValueError(f"invalid timecode: {value!r}")
    if (len(parts) == 3 and minutes >= 60) or seconds >= 60 or min(hours, minutes, seconds) < 0:
        raise ValueError(f"invalid timecode: {value!r}")
    return hours * 3600 + minutes * 60 + seconds


def format_timecode(seconds: float, *, decimals: int = 1) -> str:
    factor = 10 ** decimals
    total = max(0, int(round(float(seconds) * factor)))
    hours, remainder = divmod(total, 3600 * factor)
    minutes, remainder = divmod(remainder, 60 * factor)
    secs = remainder / factor
    width = 2 + (1 + decimals if decimals else 0)
    return f"{hours:02d}:{minutes:02d}:{secs:0{width}.{decimals}f}"


def _display_name(value: str) -> str:
    return " ".join(part.capitalize() for part in value.strip().split())


def parse_script(raw: str) -> tuple[dict, list[Scene]]:
    """Parse the notebook's SCENE format, retaining unlabelled action text."""
    meta: dict[str, str] = {}
    scenes: list[Scene] = []
    current: Scene | None = None

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _SCENE_RE.match(line)
        if match:
            idx = int(match.group("idx"))
            start, end = parse_timecode(match.group("start")), parse_timecode(match.group("end"))
            if end <= start:
                raise ValueError(f"scene {idx} ends at or before it starts")
            heading = match.group("heading").strip()
            pieces = [part.strip() for part in heading.split(" - ")]
            location = re.sub(r"^(?:INT|EXT)\.?\s*", "", pieces[0], flags=re.IGNORECASE)
            time_of_day = pieces[-1] if len(pieces) > 1 else ""
            current = Scene(idx, start, end, heading, location, time_of_day)
            scenes.append(current)
            continue

        key, sep, value = line.partition(":")
        if current is None:
            if sep and key.strip().upper() in _META_KEYS:
                meta[key.strip().lower()] = value.strip()
            continue

        if sep and key.strip().upper() == "ACTION":
            current.actions.append(value.strip())
        elif sep and re.fullmatch(r"[A-Z][A-Z0-9 .'-]{0,39}", key.strip()):
            current.dialogues.append((_display_name(key), value.strip()))
        else:
            current.actions.append(line)

    _validate_scenes(scenes)
    return meta, scenes


def parse_srt(raw: str, *, window_s: int = 90) -> list[Scene]:
    """Group subtitle cues into time-window pseudo-scenes."""
    if window_s < 1:
        raise ValueError("SRT window must be at least 1 second")
    buckets: dict[int, list[tuple[float, float, str, str | None]]] = defaultdict(list)
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.replace("\r", "").splitlines()
        time_index = next((i for i, line in enumerate(lines) if _SRT_TIME_RE.search(line)), None)
        if time_index is None:
            continue
        match = _SRT_TIME_RE.search(lines[time_index])
        assert match is not None
        start, end = parse_timecode(match.group("start")), parse_timecode(match.group("end"))
        if end <= start:
            continue
        text = html.unescape(" ".join(lines[time_index + 1:]))
        text = re.sub(r"<[^>]+>", "", text).strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        speaker = None
        speaker_match = re.match(
            r"^\[?([A-Z][A-Z0-9 _.'-]{1,39})\]?\s*:\s*(.+)$", text, flags=re.IGNORECASE
        )
        if speaker_match:
            speaker = _display_name(speaker_match.group(1))
            text = speaker_match.group(2).strip()
        bucket = int(start // window_s)
        buckets[bucket].append((start, end, text, speaker))

    scenes = []
    for idx, (_, cues) in enumerate(sorted(buckets.items()), 1):
        first, last = min(c[0] for c in cues), max(c[1] for c in cues)
        scene = Scene(idx, first, last, f"SUBTITLE SEGMENT {idx}", f"Subtitle segment {idx}")
        scene.dialogues.extend((speaker, text) for _, _, text, speaker in cues)
        scenes.append(scene)
    _validate_scenes(scenes)
    return scenes


def _validate_scenes(scenes: list[Scene]) -> None:
    if not scenes:
        raise ValueError("no scenes found; use SCENE N | HH:MM:SS-HH:MM:SS | HEADING format or a valid SRT file")
    indexes = [scene.idx for scene in scenes]
    if len(set(indexes)) != len(indexes):
        raise ValueError("scene numbers must be unique")
    for scene in scenes:
        if scene.start < 0 or scene.end <= scene.start:
            raise ValueError(f"scene {scene.idx} has an invalid time range")


def _count_hits(text: str, terms: list[str]) -> int:
    lower = text.casefold()
    return sum(len(re.findall(r"(?<!\w)" + re.escape(term.casefold()), lower)) for term in terms)


def _known_characters(scenes: list[Scene], character_weights: dict | None) -> dict[str, float]:
    if character_weights:
        weights = {}
        for name, detail in character_weights.items():
            value = detail.get("weight", 0.6) if isinstance(detail, dict) else detail
            weights[_display_name(str(name))] = float(value)
        return weights
    names = {
        speaker for scene in scenes for speaker, _ in scene.dialogues
        if speaker and speaker.casefold() not in {"speaker", "narrator"}
    }
    return {name: 0.7 for name in names}


def _characters_in_scene(scene: Scene, known: dict[str, float]) -> list[str]:
    haystack = scene.text.casefold()
    present = set()
    for speaker, _ in scene.dialogues:
        if speaker and speaker in known:
            present.add(speaker)
    for name in known:
        if re.search(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", haystack):
            present.add(name)
    return sorted(present, key=str.casefold)


def _best_quote(scene: Scene):
    best = None
    for speaker, line in scene.dialogues:
        count = len(line.split())
        if not 4 <= count <= 14 or _count_hits(line, LEXICONS["spoiler"]):
            continue
        hits = sum(_count_hits(line, LEXICONS[k]) for k in ("suspense", "emotion", "action"))
        punctuation = 0.1 if line.rstrip().endswith(("!", "?", "...")) else 0.0
        score = min(1.0, 0.3 + 0.2 * hits + punctuation)
        if best is None or score > best[2]:
            best = (speaker or "Speaker", line, score)
    return best


def _minmax(values: list[float]) -> list[float]:
    low, high = min(values), max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def extract_features(scenes: list[Scene], character_weights: dict | None = None) -> list[dict]:
    known = _known_characters(scenes, character_weights)
    rows = []
    episode_end = max(scene.end for scene in scenes)
    for scene in scenes:
        words = max(len(scene.text.split()), 1)
        quote = _best_quote(scene)
        characters = _characters_in_scene(scene, known)
        rows.append({
            "scene": scene.idx,
            "heading": scene.heading,
            "location": scene.location,
            "start": scene.start,
            "end": scene.end,
            "duration": scene.duration,
            "raw_suspense": _count_hits(scene.text, LEXICONS["suspense"]) / words * 100,
            "raw_emotion": _count_hits(scene.text, LEXICONS["emotion"]) / words * 100,
            "raw_action": _count_hits(scene.text, LEXICONS["action"]) / words * 100,
            "raw_intensity": (scene.text.count("!") + scene.text.count("?")) / words * 100,
            "character_weight": sum(known[name] for name in characters),
            "characters": characters,
            "actions": list(scene.actions),
            "quotability": quote[2] if quote else 0.0,
            "quote": quote,
            "spoiler_risk": min(
                1.0,
                (0.5 + 0.2 * min(_count_hits(scene.text, LEXICONS["spoiler"]), 2)
                 if _count_hits(scene.text, LEXICONS["spoiler"]) else 0.0)
                + (0.4 if episode_end and scene.start / episode_end >= 0.85 else 0.0),
            ),
        })

    for key in ("suspense", "emotion", "action", "intensity", "character"):
        raw_key = "character_weight" if key == "character" else f"raw_{key}"
        values = _minmax([row[raw_key] for row in rows])
        for row, value in zip(rows, values):
            row[key] = value
    for row in rows:
        row["dominant"] = max(("suspense", "emotion", "action"), key=lambda key: row[key])
    return rows


def score_scenes(features: list[dict], cfg: StoryboardConfig) -> list[dict]:
    scored = []
    for feature in features:
        base = sum(cfg.weights[key] * feature[key] for key in cfg.weights)
        peak = cfg.peak_bonus * max(feature["suspense"], feature["emotion"], feature["action"])
        feature = dict(feature)
        feature["trailer_score"] = max(0.0, min(1.0, base + peak - cfg.spoiler_penalty * feature["spoiler_risk"]))
        scored.append(feature)
    return scored


def select_scenes(scored: list[dict], cfg: StoryboardConfig) -> list[dict]:
    pool = [dict(row) for row in scored if row["spoiler_risk"] < cfg.spoiler_block_threshold]
    if not pool:
        raise ValueError("all scenes were blocked by the spoiler filter; adjust the script or spoiler settings")
    picked: list[dict] = []
    type_counts: Counter = Counter()
    locations: set[str] = set()
    while pool and len(picked) < cfg.n_scenes:
        def adjusted(row):
            type_penalty = cfg.diversity_penalty_type * max(0, type_counts[row["dominant"]] - 2)
            location_penalty = cfg.diversity_penalty_location if row["location"] in locations else 0.0
            return row["trailer_score"] - type_penalty - location_penalty

        best = max(pool, key=lambda row: (adjusted(row), row["trailer_score"], -row["scene"]))
        best["adjusted_score"] = adjusted(best)
        picked.append(best)
        type_counts[best["dominant"]] += 1
        locations.add(best["location"])
        pool.remove(best)
    return picked


def _assign_acts(selected: list[dict]) -> dict[str, list[dict]]:
    pools = {name: [] for name in ACTS}
    remaining = list(selected)
    if not remaining:
        return pools

    hook = max(remaining, key=lambda row: (row["suspense"], row["trailer_score"]))
    pools["HOOK"].append(hook)
    remaining.remove(hook)

    setup_count = min(len(remaining), max(1, round(0.25 * len(remaining)))) if remaining else 0
    setup = sorted(remaining, key=lambda row: (row["emotion"], row["trailer_score"]), reverse=True)[:setup_count]
    pools["SETUP"].extend(setup)
    for row in setup:
        remaining.remove(row)

    if len(remaining) >= 2:
        escalation = min(remaining, key=lambda row: (row["action"] + row["intensity"], row["trailer_score"]))
        pools["ESCALATION"].append(escalation)
        remaining.remove(escalation)
    pools["MONTAGE"].extend(remaining)
    return pools


def _sequence_acts(pools: dict[str, list[dict]]) -> list[tuple[str, dict]]:
    sequence = []
    for act in ACTS:
        rows = list(pools[act])
        if act == "SETUP":
            rows.sort(key=lambda row: row["start"])
        elif act in ("ESCALATION", "MONTAGE"):
            rows.sort(key=lambda row: row["action"] + row["intensity"])
        sequence.extend((act, row) for row in rows)
    return sequence


def _cut_scale(sequence: list[tuple[str, dict]], cfg: StoryboardConfig) -> tuple[float, float]:
    budget = cfg.target_duration_s - cfg.title_card_s

    def duration(scale: float) -> float:
        total = 0.0
        for act, row in sequence:
            act_cfg = ACTS[act]
            per_cut = min(act_cfg["cut_len"] * scale, row["duration"] / act_cfg["cuts"])
            total += per_cut * act_cfg["cuts"]
        return total

    max_available = duration(1e9)
    if max_available <= budget:
        full_scale = max(
            (row["duration"] / ACTS[act]["cuts"] / ACTS[act]["cut_len"] for act, row in sequence),
            default=1.0,
        )
        return full_scale, max_available
    low, high = 0.0, max(1.0, budget / 1.0)
    while duration(high) < budget:
        high *= 2
    for _ in range(70):
        mid = (low + high) / 2
        if duration(mid) < budget:
            low = mid
        else:
            high = mid
    return high, duration(high)


def _source_windows(start: float, end: float, n_cuts: int, cut_len: float) -> list[tuple[float, float]]:
    span = end - start
    cut_len = min(cut_len, span / n_cuts)
    windows = []
    for idx in range(n_cuts):
        center = start + (idx + 0.5) * span / n_cuts
        left = max(start, center - cut_len / 2)
        right = min(end, left + cut_len)
        windows.append((left, right))
    return windows


def _build_clips(sequence: list[tuple[str, dict]], scale: float) -> tuple[list[dict], float]:
    clips, trailer_time = [], 0.0
    for order, (act, row) in enumerate(sequence, 1):
        act_cfg = ACTS[act]
        n_cuts = act_cfg["cuts"]
        cut_len = min(act_cfg["cut_len"] * scale, row["duration"] / n_cuts)
        windows = _source_windows(row["start"], row["end"], n_cuts, cut_len)
        cuts = []
        clip_start = trailer_time
        for cut_number, (source_start, source_end) in enumerate(windows, 1):
            duration = source_end - source_start
            cut = {
                "cut": cut_number,
                "trailer_in": round(trailer_time, 3),
                "trailer_out": round(trailer_time + duration, 3),
                "trailer_in_tc": format_timecode(trailer_time, decimals=3),
                "trailer_out_tc": format_timecode(trailer_time + duration, decimals=3),
                "source_in_s": round(source_start, 3),
                "source_out_s": round(source_end, 3),
                "source_in_tc": format_timecode(source_start, decimals=3),
                "source_out_tc": format_timecode(source_end, decimals=3),
                "duration_s": round(duration, 3),
            }
            cuts.append(cut)
            trailer_time += duration

        quote = row["quote"]
        visual_source = (row["actions"][0] if row.get("actions") else row["heading"]).strip()
        if visual_source:
            first_sentence = re.split(r"(?<=[.!?])\s", visual_source)[0]
        else:
            first_sentence = row["heading"]
        dominant = row["dominant"]
        clips.append({
            "order": order,
            "act": act,
            "act_label": act_cfg["label"],
            "tempo": act_cfg["tempo"],
            "source_scene": {
                "scene_no": row["scene"],
                "heading": row["heading"],
                "episode_tc": f"{format_timecode(row['start'], decimals=0)} - {format_timecode(row['end'], decimals=0)}",
            },
            "dominant_mood": dominant,
            "trailer_score": round(row["trailer_score"], 4),
            "characters": row["characters"],
            "visual_description": f"{act_cfg['camera']}. {first_sentence}",
            "audio": {
                "music_cue": act_cfg["music"],
                "bpm": act_cfg["bpm"],
                "sfx": SFX[dominant],
            },
            "dialogue_vo": {"speaker": quote[0], "line": quote[1]} if quote else None,
            "transition_out": act_cfg["transition"],
            "cuts": cuts,
            "clip_start": round(clip_start, 3),
            "clip_end": round(trailer_time, 3),
        })
    return clips, trailer_time


def _music_cues(clips: list[dict], clips_end: float, title_card_s: float) -> list[dict]:
    cues = []
    for act in ACTS:
        act_clips = [clip for clip in clips if clip["act"] == act]
        if act_clips:
            cues.append({
                "type": "music_segment", "act": act,
                "start_tc": format_timecode(act_clips[0]["clip_start"]),
                "end_tc": format_timecode(act_clips[-1]["clip_end"]),
                "bpm": ACTS[act]["bpm"], "description": ACTS[act]["music"],
            })
    montage = [clip for clip in clips if clip["act"] == "MONTAGE"]
    if montage:
        montage_start = montage[0]["clip_start"]
        cues.append({
            "type": "silence_hit",
            "start_tc": format_timecode(max(0.0, montage_start - 0.8)),
            "end_tc": format_timecode(montage_start),
            "description": "Music drops out; a heartbeat and sub-bass swell lead into the montage",
        })
    cues.append({
        "type": "stinger",
        "start_tc": format_timecode(clips_end),
        "end_tc": format_timecode(clips_end + title_card_s),
        "description": "Single deep braam hit with a long reverb tail over the title card",
    })
    return cues


def _selection_report(scored: list[dict], selected: list[dict], cfg: StoryboardConfig) -> list[dict]:
    chosen = {row["scene"] for row in selected}
    report = []
    for row in scored:
        if row["spoiler_risk"] >= cfg.spoiler_block_threshold:
            decision = "Blocked: spoiler/twist/climax risk"
        elif row["scene"] in chosen:
            decision = f"Picked: strong {row['dominant']} (score {row['trailer_score']:.2f})"
        else:
            decision = f"Skipped: lower score or reduced variety (score {row['trailer_score']:.2f})"
        report.append({
            "scene": row["scene"], "heading": row["heading"], "dominant": row["dominant"],
            "score": round(row["trailer_score"], 4), "spoiler_risk": round(row["spoiler_risk"], 4),
            "decision": decision,
        })
    return report


def _validation(storyboard: dict, cfg: StoryboardConfig) -> dict:
    flat_cuts = [cut for clip in storyboard["storyboard"] for cut in clip["cuts"]]
    total = storyboard["meta"]["actual_duration_s"]
    tolerance = abs(total - cfg.target_duration_s) / cfg.target_duration_s <= 0.08
    no_spoilers = all(
        row["spoiler_risk"] < cfg.spoiler_block_threshold
        for row in storyboard["selection_report"]
        if row["scene"] in {clip["source_scene"]["scene_no"] for clip in storyboard["storyboard"]}
    )
    contiguous = all(
        abs(flat_cuts[idx]["trailer_out"] - flat_cuts[idx + 1]["trailer_in"]) < 0.002
        for idx in range(len(flat_cuts) - 1)
    )
    source_by_scene = {row["scene"]: row for row in storyboard["scene_scores"]}
    source_ranges = all(
        cut["source_out_s"] > cut["source_in_s"]
        and cut["source_in_s"] >= source_by_scene[clip["source_scene"]["scene_no"]]["start"] - 0.001
        and cut["source_out_s"] <= source_by_scene[clip["source_scene"]["scene_no"]]["end"] + 0.001
        for clip in storyboard["storyboard"] for cut in clip["cuts"]
    )
    acts = {clip["act"] for clip in storyboard["storyboard"]}
    enough_scenes_for_four_acts = len({clip["source_scene"]["scene_no"] for clip in storyboard["storyboard"]}) >= 4
    all_acts = acts == set(ACTS) if enough_scenes_for_four_acts else True
    quote_count = sum(clip["dialogue_vo"] is not None for clip in storyboard["storyboard"])
    checks = [
        {"check": "duration within 8% of target", "passed": tolerance,
         "detail": f"{total:.2f}s vs {cfg.target_duration_s:.2f}s"},
        {"check": "selected scenes are spoiler-safe", "passed": no_spoilers, "detail": ""},
        {"check": "trailer timeline is contiguous", "passed": contiguous, "detail": f"{len(flat_cuts)} cuts"},
        {"check": "all source windows have positive duration", "passed": source_ranges, "detail": ""},
        {"check": "all four acts represented when at least four scenes are selected",
         "passed": all_acts, "detail": ", ".join(sorted(acts))},
        {"check": "at least three dialogue hooks available", "passed": quote_count >= 3,
         "detail": f"{quote_count} clips have a quote"},
    ]
    # Dialogue availability and a short source are editorial warnings, not corrupt output.
    required_pass = all(check["passed"] for check in checks[:5])
    warnings = [check["check"] for check in checks[5:] if not check["passed"]]
    if not tolerance:
        warnings.append("source material could not fill the requested trailer duration")
    return {"passed": required_pass, "checks": checks, "warnings": warnings}


def build_storyboard(
    raw_input: str,
    *,
    input_format: str = "script",
    title: str | None = None,
    genre: str | None = None,
    logline: str | None = None,
    character_weights: dict | None = None,
    cfg: StoryboardConfig | None = None,
) -> dict:
    """Build a spoiler-aware storyboard from a scene-formatted script or SRT text."""
    cfg = cfg or StoryboardConfig()
    cfg.validate()
    input_format = input_format.lower()
    if input_format == "script":
        meta, scenes = parse_script(raw_input)
    elif input_format == "srt":
        meta, scenes = {}, parse_srt(raw_input, window_s=cfg.srt_window_s)
    else:
        raise ValueError("input_format must be 'script' or 'srt'")

    meta = {**meta, **{key: value for key, value in {
        "title": title, "genre": genre, "logline": logline,
    }.items() if value is not None}}
    if not meta.get("title"):
        meta["title"] = "Untitled"
    meta.setdefault("genre", "")
    meta.setdefault("logline", "")

    features = extract_features(scenes, character_weights)
    scored = score_scenes(features, cfg)
    selected = select_scenes(scored, cfg)
    pools = _assign_acts(selected)
    sequence = _sequence_acts(pools)
    scale, estimated_duration = _cut_scale(sequence, cfg)
    clips, clips_end = _build_clips(sequence, scale)
    music_cues = _music_cues(clips, clips_end, cfg.title_card_s)
    title_card = {
        "start_tc": format_timecode(clips_end),
        "end_tc": format_timecode(clips_end + cfg.title_card_s),
        "title": meta["title"],
        "tagline": meta["logline"],
        "end_line": "Coming soon",
    }
    selection_report = _selection_report(scored, selected, cfg)
    storyboard = {
        "meta": {
            "title": meta["title"], "genre": meta["genre"], "logline": meta["logline"],
            "input_format": input_format,
            "target_duration_s": cfg.target_duration_s,
            "actual_duration_s": round(clips_end + cfg.title_card_s, 3),
            "actual_duration_tc": format_timecode(clips_end + cfg.title_card_s),
            "title_card_s": cfg.title_card_s,
            "n_source_scenes": len(scenes), "n_clips": len(clips),
            "n_cuts": sum(len(clip["cuts"]) for clip in clips),
            "cut_scale": round(scale, 5) if math.isfinite(scale) else None,
            "estimated_source_footage_s": round(estimated_duration, 3),
        },
        "strategy": [
            {"act": act, "label": ACTS[act]["label"], "tempo": ACTS[act]["tempo"],
             "bpm": ACTS[act]["bpm"], "camera_language": ACTS[act]["camera"],
             "scenes": [row["scene"] for row in pools[act]]}
            for act in ACTS
        ],
        "storyboard": clips,
        "music_cues": music_cues,
        "title_card": title_card,
        "selection_report": selection_report,
        "scene_scores": [
            {key: row[key] for key in ("scene", "heading", "start", "end", "duration",
                                      "suspense", "emotion", "action", "intensity", "character",
                                      "quotability", "spoiler_risk", "dominant", "trailer_score", "characters")}
            for row in scored
        ],
        "config": asdict(cfg),
    }
    storyboard["validation"] = _validation(storyboard, cfg)
    storyboard["markdown"] = render_markdown(storyboard)
    storyboard["edit_decision_list"] = [
        {"trailer_in": cut["trailer_in_tc"], "trailer_out": cut["trailer_out_tc"],
         "act": clip["act"], "scene": clip["source_scene"]["scene_no"],
         "source_in": cut["source_in_tc"], "source_out": cut["source_out_tc"],
         "duration_s": cut["duration_s"]}
        for clip in clips for cut in clip["cuts"]
    ]
    return storyboard


def _md_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(storyboard: dict) -> str:
    meta = storyboard["meta"]
    lines = [
        f"# Trailer Storyboard — {_md_cell(meta['title'])}",
        f"**Genre:** {_md_cell(meta['genre'])}  |  **Duration:** {meta['actual_duration_tc']}  |  "
        f"**Clips:** {meta['n_clips']}  |  **Cuts:** {meta['n_cuts']}",
        "", f"> {_md_cell(meta['logline'])}", "", "## Trailer Strategy", "",
        "| Act | Tempo | BPM | Camera language | Source scenes |",
        "|---|---|---:|---|---|",
    ]
    for act in storyboard["strategy"]:
        lines.append(
            f"| {_md_cell(act['label'])} | {act['tempo']} | {act['bpm']} | "
            f"{_md_cell(act['camera_language'])} | {', '.join(map(str, act['scenes']))} |"
        )
    lines.extend(["", "## Timeline", ""])
    for clip in storyboard["storyboard"]:
        scene = clip["source_scene"]
        source_ranges = "; ".join(
            f"{cut['source_in_tc']}–{cut['source_out_tc']}" for cut in clip["cuts"]
        )
        lines.extend([
            f"### {clip['order']}. {clip['act_label']} — Scene {scene['scene_no']} "
            f"({_md_cell(scene['heading'])})",
            f"- **Trailer time:** {clip['cuts'][0]['trailer_in_tc']} → {clip['cuts'][-1]['trailer_out_tc']}",
            f"- **Source timecodes:** {source_ranges}",
            f"- **Mood:** {clip['dominant_mood']}  |  **Characters:** {', '.join(clip['characters'])}",
            f"- **Visual:** {_md_cell(clip['visual_description'])}",
            f"- **Music:** {_md_cell(clip['audio']['music_cue'])} ({clip['audio']['bpm']} BPM)",
            f"- **SFX:** {_md_cell(clip['audio']['sfx'])}",
        ])
        if clip["dialogue_vo"]:
            lines.append(
                f"- **VO / Dialogue:** {_md_cell(clip['dialogue_vo']['speaker'])}: "
                f"\"{_md_cell(clip['dialogue_vo']['line'])}\""
            )
        lines.extend([f"- **Transition out:** {_md_cell(clip['transition_out'])}", ""])

    lines.extend(["## Music Cue Sheet", "", "| Type | Act | Start | End | Description |", "|---|---|---|---|---|"])
    for cue in storyboard["music_cues"]:
        lines.append(
            f"| {cue['type']} | {_md_cell(cue.get('act', ''))} | {cue['start_tc']} | "
            f"{cue['end_tc']} | {_md_cell(cue['description'])} |"
        )
    title_card = storyboard["title_card"]
    lines.extend([
        "", "## Title Card",
        f"- **{title_card['start_tc']} → {title_card['end_tc']}**: *{_md_cell(title_card['title'])}*",
        f"- Tagline: {_md_cell(title_card['tagline'])}",
        f"- End line: {_md_cell(title_card['end_line'])}",
        "", "## Scene Selection", "", "| Scene | Heading | Dominant | Score | Decision |",
        "|---:|---|---|---:|---|",
    ])
    for row in storyboard["selection_report"]:
        lines.append(
            f"| {row['scene']} | {_md_cell(row['heading'])} | {row['dominant']} | "
            f"{row['score']:.3f} | {_md_cell(row['decision'])} |"
        )
    lines.extend(["", "## Validation", ""])
    for check in storyboard["validation"]["checks"]:
        mark = "PASS" if check["passed"] else "NOTE"
        lines.append(f"- **{mark}** {check['check']}: {_md_cell(check['detail'])}")
    if storyboard["validation"]["warnings"]:
        lines.append("")
        lines.extend(f"- Warning: {_md_cell(warning)}" for warning in storyboard["validation"]["warnings"])
    return "\n".join(lines) + "\n"


def save_storyboard(storyboard: dict, output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "trailer_storyboard.json"
    markdown_path = output / "trailer_storyboard.md"
    csv_path = output / "edit_decision_list.csv"
    validation_path = output / "storyboard_validate.json"

    json_payload = {key: value for key, value in storyboard.items() if key not in {"markdown", "edit_decision_list"}}
    json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(storyboard["markdown"], encoding="utf-8")
    validation_path.write_text(json.dumps(storyboard["validation"], ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ("trailer_in", "trailer_out", "act", "scene", "source_in", "source_out", "duration_s")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(storyboard["edit_decision_list"])
    return {
        "storyboard": str(json_path),
        "markdown": str(markdown_path),
        "edit_decision_list": str(csv_path),
        "validation": str(validation_path),
    }
