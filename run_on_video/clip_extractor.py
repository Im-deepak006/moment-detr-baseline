"""
run_on_video/clip_extractor.py

Extension layer for the Moment-DETR baseline: turns predicted
[start, end, score] windows into real, playable MP4 clips.

This module does NOT touch the model, the CLIP feature extractor, or
the prediction logic in run_on_video/run.py in any way. It only
consumes the `pred_relevant_windows` output that MomentDETRPredictor
already produces.

Uses ffmpeg-python, which is already a project dependency (see
run_on_video/data_utils.py), so no new heavyweight dependency is added.
"""
import os
import uuid
import ffmpeg


def get_video_duration(video_path: str) -> float:
    """Return the duration of a video file in seconds via ffprobe.

    Raises ValueError if duration cannot be determined.
    """
    probe = ffmpeg.probe(video_path)
    video_stream = next(
        (s for s in probe.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if video_stream is not None and video_stream.get("duration"):
        return float(video_stream["duration"])
    fmt_duration = probe.get("format", {}).get("duration")
    if fmt_duration:
        return float(fmt_duration)
    raise ValueError(f"Could not determine duration for video: {video_path}")


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.cc, or HH:MM:SS.cc for videos >= 1 hour.

    e.g. 55.0335 -> '00:55.03', 67.2583 -> '01:07.26'
    """
    if seconds is None:
        return "--:--"
    seconds = max(0.0, seconds)
    total_centiseconds = int(round(seconds * 100))
    hours, rem = divmod(total_centiseconds, 100 * 3600)
    minutes, rem = divmod(rem, 100 * 60)
    secs, centis = divmod(rem, 100)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{centis:02d}"
    return f"{minutes:02d}:{secs:02d}.{centis:02d}"


def normalize_and_validate(raw_windows, video_duration, padding=0.0):
    """
    Convert raw Moment-DETR predictions into a validated, sorted list of
    prediction dicts. Invalid entries are KEPT (marked valid=False) so
    the caller can report them rather than silently dropping data.

    Args:
        raw_windows: list of [start, end, score] (as returned by
            MomentDETRPredictor.localize_moment(...)[i]['pred_relevant_windows'])
        video_duration: float, total video duration in seconds
        padding: float, seconds of padding to add around each valid
            window before extraction (default 0 = no padding)

    Returns:
        List[dict] sorted by score descending, each with keys:
        index, start, end, score, duration, padded_start, padded_end,
        valid, reason
    """
    results = []
    for row in raw_windows:
        start, end, score = float(row[0]), float(row[1]), float(row[2])
        valid = True
        reason = None

        if start < 0:
            start = 0.0

        if end <= start:
            valid = False
            reason = "end <= start"
        elif start >= video_duration:
            valid = False
            reason = "start is beyond video duration"
        else:
            if end > video_duration:
                end = video_duration  # clamp

        if valid:
            padded_start = max(0.0, start - padding)
            padded_end = min(video_duration, end + padding)
        else:
            padded_start, padded_end = start, end

        results.append(dict(
            start=round(start, 4),
            end=round(end, 4),
            score=round(score, 4),
            duration=round(end - start, 4) if valid else 0.0,
            padded_start=round(padded_start, 4),
            padded_end=round(padded_end, 4),
            valid=valid,
            reason=reason,
        ))

    # sort by confidence score, descending (consistent with existing
    # model output ordering — see run_on_video/run.py sorted() call)
    results.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(results):
        r["index"] = i + 1

    return results

def normalize_and_validate_scored(scored_candidates, video_duration, padding=0.0):
    """
    Like normalize_and_validate, but consumes the extension's reranked
    candidate dicts (start, end, temporal_score, attribute_score,
    combined_score) instead of raw [start, end, score] triples, and
    sorts by combined_score rather than temporal score alone.
    """
    results = []
    for cand in scored_candidates:
        start, end = float(cand["start"]), float(cand["end"])
        valid, reason = True, None

        if start < 0:
            start = 0.0
        if end <= start:
            valid, reason = False, "end <= start"
        elif start >= video_duration:
            valid, reason = False, "start is beyond video duration"
        else:
            end = min(end, video_duration)

        if valid:
            padded_start = max(0.0, start - padding)
            padded_end = min(video_duration, end + padding)
        else:
            padded_start, padded_end = start, end

        results.append(dict(
            start=round(start, 4),
            end=round(end, 4),
            score=round(cand["combined_score"], 4),
            temporal_score=round(cand["temporal_score"], 4),
            attribute_score=round(cand["attribute_score"], 4),
            duration=round(end - start, 4) if valid else 0.0,
            padded_start=round(padded_start, 4),
            padded_end=round(padded_end, 4),
            valid=valid,
            reason=reason,
        ))

    results.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(results):
        r["index"] = i + 1
    return results

def extract_clip(video_path: str, start: float, end: float, output_dir: str, index: int):
    """
    Extract [start, end] seconds from video_path into a new MP4 file
    under output_dir. Does not modify or overwrite the source video.

    Returns:
        (True, output_path) on success
        (False, error_message) on failure
    """
    if end <= start:
        return False, "end <= start"

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"clip_{index:03d}_{uuid.uuid4().hex[:6]}.mp4")

    try:
        (
            ffmpeg
            .input(video_path, ss=start, t=end - start)
            .output(
                out_path,
                vcodec="libx264",
                acodec="aac",
                avoid_negative_ts="make_zero",
                loglevel="error",
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        stderr = e.stderr.decode("utf-8", errors="ignore") if e.stderr else str(e)
        return False, stderr.strip().splitlines()[-1] if stderr.strip() else "ffmpeg extraction failed"
    except Exception as e:
        return False, str(e)

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return False, "ffmpeg produced no output file"

    return True, out_path