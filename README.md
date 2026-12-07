# Autonomous Trailer Director

The project supports two inputs:

- **Video -> rendered trailer:** checkpointed, resumable pipeline -> validated `trailer.mp4`.
- **Screenplay/SRT -> trailer storyboard:** spoiler-aware scene selection -> edit plan, timestamps, music/SFX cues.

    ingest -> detect -> [extract -> analyze] x N segments -> rank -> plan -> [render] x K -> assemble -> validate

## Quick start
    pip install -r requirements.txt          # + ffmpeg on PATH
    python -m trailer_director run movie.mp4 --out outputs --target 30 --workers 4
    python -m trailer_director storyboard examples/raat_ka_saaya.txt --out outputs --target 60
    python -m trailer_director storyboard subtitles.srt --format srt --out outputs --title "My Film"
    python -m trailer_director status <video_id> --out outputs
    python -m trailer_director retry  <segment_id> --out outputs   # re-drive a dead-lettered segment
    uvicorn --factory trailer_director.api:create_app               # HTTP API
    pytest tests -q

Re-running the video `run` command **resumes**: finished stages are skipped, interrupted ones redone.
The `storyboard` command regenerates its files from the supplied text input.

The `storyboard` command reads scene-formatted screenplay text or SRT subtitles. Script input uses this format:

    TITLE: Raat Ka Saaya
    GENRE: Thriller
    LOGLINE: A brother searches a haunted mansion for his missing sister.

    SCENE 1 | 00:01:30-00:03:10 | EXT. HAVELI GATE - DUSK
    ACTION: Ravi stops in front of an old iron gate.
    RAVI: Meera yahin aayi thi. Teen din se uski koi khabar nahi.

It scores suspense, emotion, action, character presence, quotability, and spoiler risk; selects varied scenes;
and builds a four-act pacing plan with source timecodes, dialogue hooks, and music/SFX cues. This rule-based
mode runs offline and produces an editorial storyboard; it does not render a video. For SRT input, captions
are grouped into time-window pseudo-scenes (`--srt-window`, default 90 seconds). Titles and other metadata
can be supplied with `--title`, `--genre`, and `--logline`.
An optional `--characters` JSON file can assign character weights, for example
`{"Ravi": 1.0, "Meera": 0.8}`.

## Outputs (`outputs/<video_id>/`)
    final/trailer.mp4, final/trailer_validate.json, plan/plan.json, rank/candidates.json,
    segments/<segment_id>/{extract,analysis,render}/...      state: outputs/trailer.db

Storyboard outputs are written under `outputs/storyboards/<input_name>/`:

    trailer_storyboard.json, trailer_storyboard.md, edit_decision_list.csv, storyboard_validate.json

## How correctness is enforced
| Concern | Mechanism |
|---|---|
| Deterministic IDs | `video_id` = hash of file bytes; `segment_id` = video + frame range + pipeline version |
| No duplicate work | `UNIQUE(video, segment, stage, pipeline_version)` + conditional-UPDATE `claim()` |
| Atomic completion | output validated -> artifact + status written in one `BEGIN IMMEDIATE` tx |
| Partial files | every write goes to `*.part*` then `os.replace`; leftovers purged on resume |
| Crash recovery | per-video OS file lock; holder => any `PROCESSING` row is orphaned -> requeued |
| Corrupt outputs | resume scan re-hashes COMPLETED outputs; mismatch => redo |
| Stale results | each row stores an input fingerprint (stage config subset + model version + upstream checksums) |
| Retries | typed: Retryable -> exp. backoff+jitter, bounded; Fatal/unknown -> FAILED, no retry |
| Graceful degradation | up to `max_failed_segment_ratio` of segments may fail; trailer built without them |

## Scoring
`Final = .30 semantic + .20 quality + .15 action + .15 aesthetic + .10 diversity + .10 temporal`
Diversity is a set property, so it is applied during greedy selection: `1 - max cosine(candidate, already chosen)`.

**Backends.** `heuristic` (default, CPU-only): quality = Laplacian sharpness/exposure/contrast; action = Farneback flow +
frame diff; aesthetic = colourfulness/exposure/contrast *proxy*; "semantic" = representativeness vs. the video's centroid
(it cannot read your logline). `clip` (optional, needs torch + open_clip): real logline-to-frame similarity.
The `clip` backend is wired in but **not exercised by the test suite**.

## Known limits
- Single node (SQLite + threads + OS file lock). Multi-node means Postgres + a queue; the `Store` interface is the seam.
- Cut detection is histogram-based (hard cuts); dissolves/fades can be missed. Cuts land within ±`fps/detect_sample_fps` frames.
- Assembly uses stream-copy concat of identically encoded clips; no cross-dissolves yet (per-clip fades only).
- No Prometheus metrics yet; structured status is available from `status` / `GET /videos/{id}/status`.
