from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2

from main import (
    FEATURE_PROFILE_LIBRARY,
    analyse_clip_frames,
    build_patient_context,
    _resize_for_processing,
)

DATASET_SLUG = "ashfakyeafi/rppg-dataset"
EMPATICA_VARIANTS = ("empatica_data", "empatica_e4")
DEFAULT_ABLATION_PROFILES = (
    "baseline",
    "pulse_detection",
    "breathing_rate",
    "perfusion",
    "pulse_strength",
    "rhythm",
    "stability",
    "all",
)


def _subject_name(index: int) -> str:
    return f"subject_{index:03d}"


AVAILABLE_SUBJECTS = [_subject_name(index) for index in range(1, 8)]


def _run_kaggle_download(dataset_path: str, output_dir: Path) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    workspace = Path(__file__).resolve().parent
    kaggle_config = workspace / "kaggle.json"
    if kaggle_config.exists():
        env.setdefault("KAGGLE_CONFIG_DIR", str(workspace))

    kaggle_executable = Path(sys.executable).with_name("kaggle.exe")
    if not kaggle_executable.exists():
        kaggle_executable = Path(sys.executable).with_name("kaggle")

    command = [
        str(kaggle_executable),
        "datasets",
        "download",
        DATASET_SLUG,
        "-f",
        dataset_path,
        "-p",
        str(output_dir),
        "--force",
        "--quiet",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        return False

    archive_path = output_dir / f"{Path(dataset_path).name}.zip"
    if archive_path.exists():
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(output_dir)
        for _ in range(5):
            try:
                archive_path.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.5)
    return True


def download_subject_assets(subject: str, cache_dir: Path) -> dict[str, Path]:
    subject_dir = cache_dir / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    video_path = subject_dir / "video.MOV"
    hr_path = subject_dir / "HR.csv"
    tags_path = subject_dir / "tags.csv"
    track_path = subject_dir / "track.txt"

    if video_path.exists() and hr_path.exists() and tags_path.exists() and track_path.exists():
        return {
            "video": video_path,
            "hr": hr_path,
            "tags": tags_path,
            "track": track_path,
        }

    for variant in EMPATICA_VARIANTS:
        base = f"{subject}/{subject}/trial_001/{variant}"
        video_ok = video_path.exists() or _run_kaggle_download(
            f"{subject}/{subject}/trial_001/video/video.MOV",
            subject_dir,
        )
        hr_ok = hr_path.exists() or _run_kaggle_download(f"{base}/HR.csv", subject_dir)
        tags_ok = tags_path.exists() or _run_kaggle_download(f"{base}/tags.csv", subject_dir)
        track_ok = track_path.exists() or _run_kaggle_download(f"{base}/track.txt", subject_dir)
        if video_ok and hr_ok and tags_ok and track_ok:
            return {
                "video": video_path,
                "hr": hr_path,
                "tags": tags_path,
                "track": track_path,
            }

    raise FileNotFoundError(f"Could not download assets for {subject}.")


def parse_hr_csv(path: Path) -> tuple[float, float, list[float]]:
    rows = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(rows) < 3:
        raise ValueError(f"{path} does not contain enough HR samples.")
    start_ts = float(rows[0])
    sample_rate_hz = float(rows[1])
    values = [float(value) for value in rows[2:]]
    return start_ts, sample_rate_hz, values


def parse_tags(path: Path) -> list[float]:
    return [float(line.strip()) for line in path.read_text().splitlines() if line.strip()]


def parse_track(path: Path) -> int:
    content = path.read_text()
    match = re.search(r"(\d+)(?:st|nd|rd|th)\s+frames", content, re.IGNORECASE)
    return int(match.group(1)) if match else 307


def read_clip_frames(
    video_path: Path,
    start_frame: int,
    seconds: float,
    offset_seconds: float = 0.0,
) -> tuple[list[Any], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            start_frame + int(round(offset_seconds * fps)),
        )
        target_frames = max(30, int(round(seconds * fps)))
        frames: list[Any] = []
        while len(frames) < target_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(_resize_for_processing(frame))
        return frames, float(fps)
    finally:
        cap.release()


def reference_window(
    hr_start_ts: float,
    hr_rate_hz: float,
    hr_values: list[float],
    tags: list[float],
    seconds: float,
    offset_seconds: float = 0.0,
) -> tuple[float | None, float, float, float]:
    if len(tags) >= 3:
        segment_start = tags[1]
        segment_end = tags[2]
    elif len(tags) >= 2:
        segment_start = tags[0]
        segment_end = tags[1]
    else:
        segment_start = hr_start_ts
        segment_end = hr_start_ts + len(hr_values) / max(hr_rate_hz, 1e-6)

    max_offset = max(0.0, segment_end - segment_start - seconds)
    effective_offset = min(max(offset_seconds, 0.0), max_offset)
    segment_start = segment_start + effective_offset
    clip_seconds = min(seconds, max(1.0, segment_end - segment_start))
    start_index = max(0, int(round((segment_start - hr_start_ts) * hr_rate_hz)))
    sample_count = max(1, int(round(clip_seconds * hr_rate_hz)))
    end_index = min(len(hr_values), start_index + sample_count)
    window = hr_values[start_index:end_index]
    reference_hr = round(float(statistics.mean(window)), 2) if window else None
    return reference_hr, clip_seconds, segment_start, effective_offset


def mae(values: list[float]) -> float | None:
    return round(float(statistics.mean(values)), 2) if values else None


def correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2:
        return None
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denom_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    denom_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    if denom_x == 0 or denom_y == 0:
        return None
    return round(float(numerator / (denom_x * denom_y)), 3)


def parse_profiles(raw_profiles: str | None) -> list[str]:
    if not raw_profiles:
        return list(DEFAULT_ABLATION_PROFILES)
    profiles = [value.strip().lower() for value in raw_profiles.split(",") if value.strip()]
    unknown = [name for name in profiles if name not in FEATURE_PROFILE_LIBRARY]
    if unknown:
        raise ValueError(
            "Unknown feature profiles: "
            + ", ".join(unknown)
            + ". Valid profiles: "
            + ", ".join(sorted(FEATURE_PROFILE_LIBRARY))
        )
    return profiles


def build_sample_plan(count: int, offset_step: float) -> list[tuple[str, float]]:
    sample_plan: list[tuple[str, float]] = []
    round_index = 0
    while len(sample_plan) < count:
        for subject in AVAILABLE_SUBJECTS:
            sample_plan.append((subject, round_index * offset_step))
            if len(sample_plan) >= count:
                break
        round_index += 1
    return sample_plan


def evaluate_subject(
    subject: str,
    cache_dir: Path,
    seconds: float,
    offset_seconds: float = 0.0,
    feature_profile: str = "all",
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assets = download_subject_assets(subject, cache_dir)
    hr_start_ts, hr_rate_hz, hr_values = parse_hr_csv(assets["hr"])
    tags = parse_tags(assets["tags"])
    start_frame = parse_track(assets["track"])
    reference_hr, clip_seconds, segment_start_ts, effective_offset = reference_window(
        hr_start_ts,
        hr_rate_hz,
        hr_values,
        tags,
        seconds=seconds,
        offset_seconds=offset_seconds,
    )
    frames_bgr, fps = read_clip_frames(
        assets["video"],
        start_frame=start_frame,
        seconds=clip_seconds,
        offset_seconds=effective_offset,
    )
    if len(frames_bgr) < 30:
        raise RuntimeError(f"{subject} produced only {len(frames_bgr)} frames.")

    started = time.perf_counter()
    result = analyse_clip_frames(
        frames_bgr,
        fps=fps,
        include_preview=False,
        feature_profile=feature_profile,
        patient_context=patient_context,
    )
    elapsed = round(time.perf_counter() - started, 2)

    resolved_hr = result.get("heart_rate_bpm")
    raw_model_hr = result.get("raw_model_heart_rate_bpm")
    signal_hr = result.get("signal_heart_rate_bpm")
    roi_hr = result.get("roi_summary", {}).get("fallback_heart_rate_bpm")
    model_error = (
        round(abs(float(resolved_hr) - reference_hr), 2)
        if resolved_hr is not None and reference_hr is not None
        else None
    )
    raw_model_error = (
        round(abs(float(raw_model_hr) - reference_hr), 2)
        if raw_model_hr is not None and reference_hr is not None
        else None
    )
    signal_error = (
        round(abs(float(signal_hr) - reference_hr), 2)
        if signal_hr is not None and reference_hr is not None
        else None
    )
    roi_error = (
        round(abs(float(roi_hr) - reference_hr), 2)
        if roi_hr is not None and reference_hr is not None
        else None
    )

    return {
        "feature_profile": feature_profile,
        "subject": subject,
        "sample_id": f"{subject}@{int(round(effective_offset))}s",
        "clip_offset_seconds": round(effective_offset, 2),
        "reference_hr_bpm": reference_hr,
        "model_hr_bpm": resolved_hr,
        "raw_model_hr_bpm": raw_model_hr,
        "signal_hr_bpm": signal_hr,
        "heart_rate_source": result.get("heart_rate_source"),
        "roi_hr_bpm": roi_hr,
        "model_abs_error_bpm": model_error,
        "raw_model_abs_error_bpm": raw_model_error,
        "signal_abs_error_bpm": signal_error,
        "roi_abs_error_bpm": roi_error,
        "confidence": result.get("confidence"),
        "raw_model_confidence": result.get("raw_model_confidence"),
        "feature_flags": json.dumps(result.get("feature_flags", {}), sort_keys=True),
        "hrv_ms": result.get("hrv_ms"),
        "raw_model_hrv_ms": result.get("raw_model_hrv_ms"),
        "hrv_source": result.get("hrv_source"),
        "respiratory_rate_brpm": result.get("respiratory_rate_brpm"),
        "respiratory_quality": result.get("respiratory_quality"),
        "respiratory_source": result.get("respiratory_source"),
        "pulse_strength_score": result.get("pulse_strength_score"),
        "pulse_strength_state": result.get("pulse_strength_state"),
        "stability_score": result.get("stability_score"),
        "stability_state": result.get("stability_state"),
        "perfusion_strength_score": result.get("perfusion_strength_score"),
        "perfusion_strength_state": result.get("perfusion_strength_state"),
        "arrhythmia_score": result.get("arrhythmia_score"),
        "arrhythmia_state": result.get("arrhythmia_state"),
        "arrhythmia_flag": result.get("arrhythmia_flag"),
        "sepsis_risk_score": result.get("sepsis_risk_score"),
        "sepsis_risk_state": result.get("sepsis_risk_state"),
        "sepsis_risk_source": result.get("sepsis_risk_source"),
        "perfusion_state": result.get("perfusion_state"),
        "directional_perfusion_state": result.get("directional_perfusion_state"),
        "perfusion_stress_score": result.get("perfusion_stress_score"),
        "objective_confidence": result.get("confidence_breakdown", {}).get("objective_confidence"),
        "signal_quality": result.get("confidence_breakdown", {}).get("signal_quality"),
        "signal_cluster_confidence": result.get("confidence_breakdown", {}).get("signal_cluster_confidence"),
        "detection_coverage": result.get("confidence_breakdown", {}).get("detection_coverage"),
        "heart_rate_agreement": result.get("confidence_breakdown", {}).get("heart_rate_agreement"),
        "detector_backend": result.get("roi_summary", {}).get("backend"),
        "signal_source": result.get("roi_summary", {}).get("signal_source"),
        "measurement_prior_keys": ",".join(sorted(result.get("measurement_priors", {}).keys())),
        "signal_cluster_support": result.get("roi_summary", {}).get("signal_cluster", {}).get("support"),
        "signal_cluster_spread_bpm": result.get("roi_summary", {}).get("signal_cluster", {}).get("spread_bpm"),
        "roi_detections": result.get("roi_summary", {}).get("detections"),
        "roi_tracked_frames": result.get("roi_summary", {}).get("tracked_frames"),
        "roi_sampled_frames": result.get("roi_summary", {}).get("sampled_frames"),
        "segment_start_ts": segment_start_ts,
        "clip_seconds": round(clip_seconds, 2),
        "fps": round(float(fps), 2),
        "runtime_seconds": elapsed,
        "ok": result.get("ok"),
        "error": result.get("error"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    model_errors = [row["model_abs_error_bpm"] for row in rows if row["model_abs_error_bpm"] is not None]
    raw_model_errors = [
        row["raw_model_abs_error_bpm"] for row in rows if row["raw_model_abs_error_bpm"] is not None
    ]
    signal_errors = [row["signal_abs_error_bpm"] for row in rows if row["signal_abs_error_bpm"] is not None]
    roi_errors = [row["roi_abs_error_bpm"] for row in rows if row["roi_abs_error_bpm"] is not None]
    confidences = [float(row["confidence"]) for row in rows if row["confidence"] is not None]
    raw_confidences = [
        float(row["raw_model_confidence"]) for row in rows if row["raw_model_confidence"] is not None
    ]
    confidence_error_pairs = [
        (float(row["confidence"]), float(row["model_abs_error_bpm"]))
        for row in rows
        if row["confidence"] is not None and row["model_abs_error_bpm"] is not None
    ]
    raw_confidence_error_pairs = [
        (float(row["raw_model_confidence"]), float(row["model_abs_error_bpm"]))
        for row in rows
        if row["raw_model_confidence"] is not None and row["model_abs_error_bpm"] is not None
    ]

    return {
        "count": len(rows),
        "successful_runs": sum(1 for row in rows if row.get("ok")),
        "model_mae_bpm": mae(model_errors),
        "raw_model_mae_bpm": mae(raw_model_errors),
        "signal_mae_bpm": mae(signal_errors),
        "roi_mae_bpm": mae(roi_errors),
        "model_within_5_bpm": sum(1 for value in model_errors if value <= 5.0),
        "model_within_10_bpm": sum(1 for value in model_errors if value <= 10.0),
        "average_confidence": round(float(statistics.mean(confidences)), 3) if confidences else None,
        "average_raw_model_confidence": round(float(statistics.mean(raw_confidences)), 3)
        if raw_confidences
        else None,
        "confidence_error_correlation": (
            correlation(
                [confidence for confidence, _ in confidence_error_pairs],
                [error for _, error in confidence_error_pairs],
            )
            if confidence_error_pairs
            else None
        ),
        "raw_confidence_error_correlation": (
            correlation(
                [confidence for confidence, _ in raw_confidence_error_pairs],
                [error for _, error in raw_confidence_error_pairs],
            )
            if raw_confidence_error_pairs
            else None
        ),
    }


def build_variant_summaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("feature_profile") or "unknown"), []).append(row)

    summaries = {variant: build_summary(group_rows) for variant, group_rows in grouped.items()}
    baseline_mae = summaries.get("baseline", {}).get("model_mae_bpm")
    baseline_conf = summaries.get("baseline", {}).get("average_confidence")
    for variant, summary in summaries.items():
        mae_value = summary.get("model_mae_bpm")
        conf_value = summary.get("average_confidence")
        summary["delta_vs_baseline_mae_bpm"] = (
            round(float(mae_value - baseline_mae), 2)
            if mae_value is not None and baseline_mae is not None
            else None
        )
        summary["delta_vs_baseline_confidence"] = (
            round(float(conf_value - baseline_conf), 3)
            if conf_value is not None and baseline_conf is not None
            else None
        )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--offset-step", type=float, default=60.0)
    parser.add_argument(
        "--profiles",
        type=str,
        default=",".join(DEFAULT_ABLATION_PROFILES),
        help="Comma-separated feature profiles to evaluate.",
    )
    parser.add_argument("--patient-age", type=str, default=None)
    parser.add_argument("--patient-gender", type=str, default=None)
    parser.add_argument("--medical-history", type=str, default=None)
    parser.add_argument("--patient-context-json", type=str, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("validation_cache"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("validation_runs"),
    )
    args = parser.parse_args()

    profiles = parse_profiles(args.profiles)
    sample_plan = build_sample_plan(args.count, args.offset_step)
    patient_context = build_patient_context(
        age=args.patient_age,
        gender=args.patient_gender,
        medical_history=args.medical_history,
        raw_context_json=args.patient_context_json,
    )
    rows: list[dict[str, Any]] = []

    for feature_profile in profiles:
        print(f"[variant] {feature_profile}")
        for subject, offset_seconds in sample_plan:
            print(f"[validate] {feature_profile} {subject} offset={offset_seconds}")
            row = evaluate_subject(
                subject,
                cache_dir=args.cache_dir,
                seconds=args.seconds,
                offset_seconds=offset_seconds,
                feature_profile=feature_profile,
                patient_context=patient_context,
            )
            rows.append(row)
            print(
                json.dumps(
                    {
                        "feature_profile": row["feature_profile"],
                        "sample_id": row["sample_id"],
                        "reference_hr_bpm": row["reference_hr_bpm"],
                        "model_hr_bpm": row["model_hr_bpm"],
                        "raw_model_hr_bpm": row["raw_model_hr_bpm"],
                        "signal_hr_bpm": row["signal_hr_bpm"],
                        "model_abs_error_bpm": row["model_abs_error_bpm"],
                        "confidence": row["confidence"],
                        "raw_model_confidence": row["raw_model_confidence"],
                        "signal_quality": row["signal_quality"],
                    }
                )
            )

    summary = {
        "sample_count": len(sample_plan),
        "variants": profiles,
        "total_runs": len(rows),
        "patient_context_used": patient_context,
    }
    variant_summaries = build_variant_summaries(rows)
    if variant_summaries:
        best_variant = min(
            (
                (name, values["model_mae_bpm"])
                for name, values in variant_summaries.items()
                if values.get("model_mae_bpm") is not None
            ),
            key=lambda item: item[1],
            default=None,
        )
        summary["best_variant_by_mae"] = (
            {"feature_profile": best_variant[0], "model_mae_bpm": best_variant[1]}
            if best_variant
            else None
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_prefix = "ablation" if len(profiles) > 1 else "validation"
    json_path = args.output_dir / f"{output_prefix}-{timestamp}.json"
    csv_path = args.output_dir / f"{output_prefix}-{timestamp}.csv"
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "variant_summaries": variant_summaries,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(csv_path, rows)

    print(json.dumps({"summary": summary, "variant_summaries": variant_summaries}, indent=2))
    print(f"json={json_path}")
    print(f"csv={csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
