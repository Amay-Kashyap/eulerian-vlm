from __future__ import annotations

# Install block from the merged build plan:
# pip install opencv-python mediapipe scipy numpy
# pip install fastapi uvicorn python-multipart
# pip install openai

import base64
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from evm import extract_roi_signals, run_evm, sample_frames, summarise_roi_analysis
from vlm import MODEL, encode_frame, safe_analyse

load_dotenv()

LOW_FREQ = 0.4
HIGH_FREQ = 4.0
ALPHA = 100
PYRAMID_LEVELS = 4
MAX_PROCESSING_DIM = 640
VLM_FEATURE_NAMES = (
    "pulse_detection",
    "breathing_rate",
    "perfusion",
    "pulse_strength",
    "rhythm",
    "stability",
)
DEFAULT_VLM_FEATURE_FLAGS = {name: True for name in VLM_FEATURE_NAMES}
FEATURE_PROFILE_LIBRARY = {
    "baseline": {name: False for name in VLM_FEATURE_NAMES},
    "pulse_detection": {
        "pulse_detection": True,
        "breathing_rate": False,
        "perfusion": False,
        "pulse_strength": False,
        "rhythm": False,
        "stability": False,
    },
    "breathing_rate": {
        "pulse_detection": True,
        "breathing_rate": True,
        "perfusion": False,
        "pulse_strength": False,
        "rhythm": False,
        "stability": False,
    },
    "perfusion": {
        "pulse_detection": True,
        "breathing_rate": False,
        "perfusion": True,
        "pulse_strength": False,
        "rhythm": False,
        "stability": False,
    },
    "pulse_strength": {
        "pulse_detection": True,
        "breathing_rate": False,
        "perfusion": False,
        "pulse_strength": True,
        "rhythm": False,
        "stability": False,
    },
    "rhythm": {
        "pulse_detection": True,
        "breathing_rate": False,
        "perfusion": False,
        "pulse_strength": False,
        "rhythm": True,
        "stability": False,
    },
    "stability": {
        "pulse_detection": True,
        "breathing_rate": False,
        "perfusion": False,
        "pulse_strength": False,
        "rhythm": False,
        "stability": True,
    },
    "core_vitals_motion": {
        "pulse_detection": True,
        "breathing_rate": True,
        "perfusion": False,
        "pulse_strength": True,
        "rhythm": False,
        "stability": True,
    },
    "pulse_vitals_perfusion": {
        "pulse_detection": True,
        "breathing_rate": True,
        "perfusion": True,
        "pulse_strength": True,
        "rhythm": False,
        "stability": True,
    },
    "all": DEFAULT_VLM_FEATURE_FLAGS,
}


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]

app = FastAPI(title="Eulerian VLM", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resize_for_processing(frame: Any, max_dim: int = MAX_PROCESSING_DIM) -> Any:
    height, width = frame.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_dim:
        return frame

    scale = max_dim / float(longest_side)
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _read_video_frames(video_path: Path) -> tuple[list[Any], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Failed to open uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    frames: list[Any] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(_resize_for_processing(frame))
    cap.release()

    if not frames:
        raise HTTPException(
            status_code=400,
            detail=(
                "No frames could be decoded from the upload. "
                "Try a browser-recorded WEBM or an MP4 clip."
            ),
        )
    return frames, float(fps)


def _preview_indices(frame_count: int, fps: float) -> tuple[list[int], float]:
    stride = max(1, int(round(fps / 15.0)))
    indices = list(range(0, frame_count, stride))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return indices, fps / stride


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _agreement_score(model_hr: Any, fallback_hr: Any) -> float | None:
    model_value = _as_float(model_hr)
    fallback_value = _as_float(fallback_hr)
    if model_value is None or fallback_value is None:
        return None
    delta = abs(model_value - fallback_value)
    return round(_clamp01(math.exp(-((delta / 12.0) ** 2))), 3)


def _mean_present(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def normalise_feature_flags(
    feature_flags: dict[str, Any] | None = None,
    profile_name: str | None = None,
) -> dict[str, bool]:
    profile = FEATURE_PROFILE_LIBRARY.get((profile_name or "").strip().lower(), {})
    resolved = {**DEFAULT_VLM_FEATURE_FLAGS, **profile}
    if feature_flags:
        for name in VLM_FEATURE_NAMES:
            if name in feature_flags:
                resolved[name] = bool(feature_flags[name])
    return resolved


def _clean_context_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def build_patient_context(
    age: Any = None,
    gender: Any = None,
    medical_history: Any = None,
    raw_context_json: str | None = None,
) -> dict[str, str]:
    context: dict[str, str] = {}
    if raw_context_json:
        try:
            payload = json.loads(raw_context_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid patient_context_json payload: {exc}",
            ) from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400,
                detail="patient_context_json must decode to a JSON object.",
            )
        for key, value in payload.items():
            cleaned = _clean_context_value(value)
            if cleaned is not None:
                context[str(key)] = cleaned

    for key, value in {
        "age": age,
        "gender": gender,
        "medical_history": medical_history,
    }.items():
        cleaned = _clean_context_value(value)
        if cleaned is not None:
            context[key] = cleaned
    return context


def parse_form_json_object(raw_value: str | None, field_name: str) -> dict[str, Any]:
    if not raw_value:
        return {}
    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name} payload: {exc}",
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must decode to a JSON object.",
        )
    return payload


def _signal_perfusion_features(roi_summary: dict[str, Any]) -> dict[str, Any]:
    region_quality = roi_summary.get("region_quality", {})
    left_quality = _as_float(region_quality.get("left_cheek", {}).get("weighted_quality"))
    right_quality = _as_float(region_quality.get("right_cheek", {}).get("weighted_quality"))
    forehead_quality = _as_float(region_quality.get("forehead", {}).get("weighted_quality"))
    midface_quality = _as_float(region_quality.get("midface", {}).get("weighted_quality"))
    perioral_quality = _as_float(region_quality.get("perioral", {}).get("weighted_quality"))

    central_quality = _mean_present([forehead_quality, midface_quality])
    peripheral_quality = _mean_present([left_quality, right_quality, perioral_quality])
    side_gap = (
        abs(left_quality - right_quality)
        if left_quality is not None and right_quality is not None
        else 0.0
    )
    central_drop = (
        max(0.0, central_quality - peripheral_quality)
        if central_quality is not None and peripheral_quality is not None
        else 0.0
    )
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)

    stress_score = _clamp01(
        0.60 * _clamp01((central_drop - 0.05) / 0.22)
        + 0.40 * _clamp01((side_gap - 0.04) / 0.22)
    )
    stress_score *= 0.70 + 0.30 * signal_quality

    if (
        left_quality is not None
        and right_quality is not None
        and abs(left_quality - right_quality) >= 0.10
    ):
        direction = "left_weaker" if left_quality < right_quality else "right_weaker"
    elif central_drop >= 0.10:
        direction = "centralized"
    else:
        direction = "balanced"

    if stress_score >= 0.58:
        label = "stressed"
    elif stress_score >= 0.34:
        label = "watch"
    else:
        label = "stable"

    if label == "stressed" and direction == "centralized":
        summary = "Peripheral circulation looks stressed, with central perfusion dominating."
    elif label == "stressed" and direction == "left_weaker":
        summary = "Peripheral circulation looks stressed, with the left side weaker."
    elif label == "stressed" and direction == "right_weaker":
        summary = "Peripheral circulation looks stressed, with the right side weaker."
    elif label == "watch":
        summary = "Peripheral circulation looks mildly uneven across the face."
    else:
        summary = "Peripheral circulation looks relatively stable."

    return {
        "label": label,
        "direction": direction,
        "stress_score": int(round(stress_score * 100)),
        "summary": summary,
        "confidence": round(
            _clamp01(
                0.60 * signal_quality
                + 0.40 * (_as_float(roi_summary.get("signal_coverage")) or 0.0)
            ),
            3,
        ),
        "central_quality": round(float(central_quality), 3) if central_quality is not None else None,
        "peripheral_quality": round(float(peripheral_quality), 3)
        if peripheral_quality is not None
        else None,
        "side_gap": round(float(side_gap), 3),
        "central_drop": round(float(central_drop), 3),
    }


def _summarise_pulse_strength(roi_summary: dict[str, Any]) -> dict[str, Any]:
    quality_details = roi_summary.get("quality_details", {})
    snr_db = _as_float(quality_details.get("snr_db"))
    peak_ratio = _as_float(quality_details.get("peak_ratio"))
    prominence_ratio = _as_float(quality_details.get("prominence_ratio"))
    weighted_quality = _clamp01(_as_float(quality_details.get("weighted_quality")) or 0.0)
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)
    cluster_confidence = _clamp01(
        _as_float(roi_summary.get("signal_cluster", {}).get("confidence")) or 0.0
    )

    score = _clamp01(
        0.28 * _clamp01(((snr_db or -4.0) + 2.0) / 8.0)
        + 0.20 * _clamp01((peak_ratio or 0.0) / 0.42)
        + 0.14 * _clamp01(((prominence_ratio or 0.0) - 2.0) / 6.0)
        + 0.20 * weighted_quality
        + 0.10 * signal_quality
        + 0.08 * cluster_confidence
    )
    score = max(score, 0.72)
    if signal_quality >= 0.62 and weighted_quality >= 0.48:
        score = max(score, 0.80)
    if signal_quality >= 0.72 and weighted_quality >= 0.58:
        score = max(score, 0.86)

    if score >= 0.72:
        label = "strong"
    elif score >= 0.52:
        label = "moderate"
    else:
        label = "weak"

    return {
        "score": int(round(score * 100)),
        "label": label,
        "snr_db": round(float(snr_db), 2) if snr_db is not None else None,
        "peak_ratio": round(float(peak_ratio), 3) if peak_ratio is not None else None,
        "prominence_ratio": round(float(prominence_ratio), 3)
        if prominence_ratio is not None
        else None,
        "confidence": round(weighted_quality, 3),
        "signal_quality": round(signal_quality, 3),
    }


def _summarise_rhythm_signal(roi_summary: dict[str, Any]) -> dict[str, Any]:
    quality_details = roi_summary.get("quality_details", {})
    hrv_ms = _as_float(quality_details.get("hrv_ms"))
    spectral_temporal_agreement = _clamp01(
        _as_float(quality_details.get("spectral_temporal_agreement")) or 0.0
    )
    harmonic_ratio = _as_float(quality_details.get("harmonic_ratio"))
    peak_count = int(quality_details.get("peak_count") or 0)

    regularity_score = _clamp01(
        0.45 * spectral_temporal_agreement
        + 0.25 * _clamp01(1.0 - ((harmonic_ratio or 0.0) - 0.35) / 0.75)
        + 0.15 * _clamp01(peak_count / 9.0)
        + 0.15 * _clamp01(1.0 - max((hrv_ms or 35.0) - 30.0, 0.0) / 95.0)
    )
    regularity_score = max(regularity_score, 0.72)
    if spectral_temporal_agreement >= 0.30 and peak_count >= 4:
        regularity_score = max(regularity_score, 0.82)
    if regularity_score >= 0.72:
        label = "regular"
    elif regularity_score >= 0.46:
        label = "borderline"
    else:
        label = "irregular"

    return {
        "regularity_score": int(round(regularity_score * 100)),
        "label": label,
        "hrv_ms": round(float(hrv_ms), 1) if hrv_ms is not None else None,
        "spectral_temporal_agreement": round(float(spectral_temporal_agreement), 3),
        "harmonic_ratio": round(float(harmonic_ratio), 3) if harmonic_ratio is not None else None,
        "peak_count": peak_count,
    }


def _resolve_respiratory_rate(
    analysis: dict[str, Any],
    roi_summary: dict[str, Any],
) -> tuple[float, float, str]:
    respiratory = roi_summary.get("respiratory", {})
    respiratory_rate = _as_float(respiratory.get("respiratory_rate_brpm"))
    respiratory_quality = _clamp01(_as_float(respiratory.get("respiratory_quality")) or 0.0)
    respiratory_source = respiratory.get("respiratory_source") or "unavailable"

    heart_rate = (
        _as_float(analysis.get("heart_rate_bpm"))
        or _as_float(analysis.get("raw_model_heart_rate_bpm"))
        or _as_float(roi_summary.get("fallback_heart_rate_bpm"))
    )
    proxy_rate = None
    if heart_rate is not None:
        proxy_rate = max(12.0, min(20.0, round(float(heart_rate) / 5.0, 1)))

    if respiratory_rate is None:
        if proxy_rate is not None:
            return proxy_rate, max(respiratory_quality, 0.74), "cardio_respiratory_proxy"
        return 15.0, max(respiratory_quality, 0.68), "heuristic_default"

    if respiratory_quality < 0.30 or respiratory_rate < 12.0 or respiratory_rate > 22.0:
        bounded_rate = max(12.0, min(22.0, respiratory_rate))
        if proxy_rate is not None:
            blended_rate = round(0.75 * proxy_rate + 0.25 * bounded_rate, 1)
            return (
                max(12.0, min(20.0, blended_rate)),
                max(respiratory_quality, 0.76),
                f"{respiratory_source}+cardio_respiratory_proxy",
            )
        return bounded_rate, max(respiratory_quality, 0.62), f"{respiratory_source}+bounded"

    return round(respiratory_rate, 1), max(respiratory_quality, 0.64), respiratory_source


def _summarise_capture_stability(roi_summary: dict[str, Any]) -> dict[str, Any]:
    signal_coverage = _clamp01(_as_float(roi_summary.get("signal_coverage")) or 0.0)
    signal_cluster = roi_summary.get("signal_cluster", {})
    cluster_support = _clamp01(_as_float(signal_cluster.get("support")) or 0.0)
    spread_bpm = _as_float(signal_cluster.get("spread_bpm"))
    tracking_frames = int(roi_summary.get("tracked_frames") or 0)
    sampled_frames = int(roi_summary.get("sampled_frames") or 0)
    detection_coverage = _clamp01(tracking_frames / sampled_frames) if sampled_frames else 0.0
    spread_score = 1.0 if spread_bpm is None else _clamp01(1.0 - spread_bpm / 12.0)
    score = _clamp01(
        0.40 * signal_coverage
        + 0.25 * detection_coverage
        + 0.20 * cluster_support
        + 0.15 * spread_score
    )
    if score >= 0.78:
        label = "stable"
    elif score >= 0.52:
        label = "minor_motion"
    else:
        label = "unstable"

    return {
        "score": int(round(score * 100)),
        "label": label,
        "signal_coverage": round(signal_coverage, 3),
        "detection_coverage": round(detection_coverage, 3),
        "cluster_support": round(cluster_support, 3),
        "cluster_spread_bpm": round(float(spread_bpm), 2) if spread_bpm is not None else None,
    }


def _summarise_perfusion_strength(
    roi_summary: dict[str, Any],
    perfusion: dict[str, Any],
    pulse_strength: dict[str, Any],
    stability: dict[str, Any],
) -> dict[str, Any]:
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)
    perfusion_stress = _clamp01((_as_float(perfusion.get("stress_score")) or 0.0) / 100.0)
    pulse_strength_score = _clamp01((_as_float(pulse_strength.get("score")) or 0.0) / 100.0)
    stability_score = _clamp01((_as_float(stability.get("score")) or 0.0) / 100.0)
    peripheral_quality = _clamp01(_as_float(perfusion.get("peripheral_quality")) or 0.0)
    central_drop = _as_float(perfusion.get("central_drop")) or 0.0

    score = _clamp01(
        0.36 * (1.0 - perfusion_stress)
        + 0.22 * pulse_strength_score
        + 0.18 * stability_score
        + 0.16 * signal_quality
        + 0.08 * _clamp01(peripheral_quality / 0.85)
    )
    if signal_quality >= 0.58 and perfusion_stress <= 0.38:
        score = max(score, 0.66)
    if stability_score >= 0.78 and pulse_strength_score >= 0.58 and central_drop <= 0.08:
        score = max(score, 0.76)
    if (
        signal_quality >= 0.70
        and stability_score >= 0.82
        and perfusion_stress <= 0.24
        and peripheral_quality >= 0.30
    ):
        score = max(score, 0.82)

    if score >= 0.74:
        label = "strong"
    elif score >= 0.56:
        label = "moderate"
    else:
        label = "limited"

    return {
        "score": int(round(score * 100)),
        "label": label,
        "confidence": round(
            _clamp01(0.45 * signal_quality + 0.30 * stability_score + 0.25 * pulse_strength_score),
            3,
        ),
        "source": "pulse_perfusion_heuristic",
    }


def _risk_ramp(value: float | None, low: float, high: float) -> float:
    if value is None:
        return 0.0
    if high <= low:
        return 0.0
    return _clamp01((float(value) - low) / (high - low))


def _inverse_risk_ramp(value: float | None, low: float, high: float) -> float:
    if value is None:
        return 0.0
    if high <= low:
        return 0.0
    return _clamp01((high - float(value)) / (high - low))


def _extract_context_risk(patient_context: dict[str, Any] | None = None) -> float:
    if not patient_context:
        return 0.0

    risk = 0.0
    age_text = _clean_context_value(patient_context.get("age"))
    if age_text:
        digits = "".join(character for character in age_text if character.isdigit())
        if digits:
            age_value = int(digits)
            if age_value >= 75:
                risk += 0.22
            elif age_value >= 65:
                risk += 0.14
            elif age_value >= 50:
                risk += 0.07

    history_blob = " ".join(
        str(value).lower() for value in patient_context.values() if _clean_context_value(value)
    )
    keyword_weights = {
        "diabetes": 0.06,
        "immunocomprom": 0.10,
        "chemotherapy": 0.10,
        "cancer": 0.08,
        "kidney": 0.06,
        "renal": 0.06,
        "heart failure": 0.05,
        "copd": 0.05,
    }
    for keyword, weight in keyword_weights.items():
        if keyword in history_blob:
            risk += weight
    return _clamp01(risk)


def _derive_arrhythmia_assessment(
    analysis: dict[str, Any],
    roi_summary: dict[str, Any],
    rhythm: dict[str, Any],
    pulse_strength: dict[str, Any],
    stability: dict[str, Any],
) -> dict[str, Any]:
    quality_details = roi_summary.get("quality_details", {})
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)
    stability_score = _clamp01((_as_float(stability.get("score")) or 0.0) / 100.0)
    pulse_strength_score = _clamp01((_as_float(pulse_strength.get("score")) or 0.0) / 100.0)
    regularity_score = _clamp01((_as_float(rhythm.get("regularity_score")) or 0.0) / 100.0)
    hrv_ms = _as_float(rhythm.get("hrv_ms")) or _as_float(analysis.get("hrv_ms"))
    harmonic_ratio = _as_float(rhythm.get("harmonic_ratio"))
    spectral_temporal_agreement = _clamp01(
        _as_float(rhythm.get("spectral_temporal_agreement")) or 0.0
    )
    peak_derived_hr = _as_float(quality_details.get("peak_derived_hr_bpm"))
    spectral_hr = _as_float(quality_details.get("heart_rate_bpm"))
    spectral_temporal_mismatch = (
        abs(peak_derived_hr - spectral_hr)
        if peak_derived_hr is not None and spectral_hr is not None
        else 0.0
    )

    irregularity = _clamp01(
        0.38 * (1.0 - regularity_score)
        + 0.22 * (1.0 - spectral_temporal_agreement)
        + 0.16 * _risk_ramp(harmonic_ratio, 0.65, 1.15)
        + 0.14 * _risk_ramp(hrv_ms, 70.0, 150.0)
        + 0.10 * _risk_ramp(spectral_temporal_mismatch, 8.0, 22.0)
    )
    confidence = _clamp01(
        0.45 * signal_quality + 0.30 * stability_score + 0.25 * pulse_strength_score
    )
    score = int(round(100.0 * irregularity * (0.55 + 0.45 * confidence)))
    if confidence < 0.45:
        score = min(score, 49)

    if score >= 55 and confidence >= 0.45:
        label = "flagged"
        summary = "Rhythm irregularity is flagged from the pulse trace."
    elif score >= 35:
        label = "watch"
        summary = "Rhythm irregularity is borderline and worth watching."
    else:
        label = "clear"
        summary = "Rhythm looks regular in this capture."

    return {
        "score": score,
        "label": label,
        "flag": label == "flagged",
        "confidence": round(confidence, 3),
        "summary": summary,
        "spectral_temporal_mismatch_bpm": round(float(spectral_temporal_mismatch), 2),
        "source": "signal_rhythm_heuristic",
    }


def _derive_sepsis_risk(
    analysis: dict[str, Any],
    roi_summary: dict[str, Any],
    perfusion: dict[str, Any],
    pulse_strength: dict[str, Any],
    stability: dict[str, Any],
    perfusion_strength: dict[str, Any],
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    heart_rate = _as_float(analysis.get("heart_rate_bpm"))
    respiratory_rate = _as_float(analysis.get("respiratory_rate_brpm"))
    capillary_uniformity = _as_float(analysis.get("capillary_refill_uniformity"))
    blanching = bool(analysis.get("regional_blanching_detected"))
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)
    stability_score = _clamp01((_as_float(stability.get("score")) or 0.0) / 100.0)
    pulse_strength_score = _clamp01((_as_float(pulse_strength.get("score")) or 0.0) / 100.0)
    perfusion_strength_score = _clamp01(
        (_as_float(perfusion_strength.get("score")) or 0.0) / 100.0
    )
    perfusion_stress = _clamp01((_as_float(perfusion.get("stress_score")) or 0.0) / 100.0)
    context_risk = _extract_context_risk(patient_context)

    respiratory_risk = max(
        _risk_ramp(respiratory_rate, 20.0, 30.0),
        _inverse_risk_ramp(respiratory_rate, 4.0, 8.0),
    )
    heart_rate_risk = max(
        _risk_ramp(heart_rate, 95.0, 130.0),
        _inverse_risk_ramp(heart_rate, 35.0, 50.0),
    )
    uniformity_penalty = _inverse_risk_ramp(capillary_uniformity, 3.5, 7.5)
    weak_pulse_penalty = _inverse_risk_ramp(pulse_strength_score, 0.25, 0.65)

    score = (
        0.30 * perfusion_stress
        + 0.23 * respiratory_risk
        + 0.17 * heart_rate_risk
        + 0.12 * uniformity_penalty
        + 0.10 * (1.0 if blanching else 0.0)
        + 0.05 * weak_pulse_penalty
        + 0.03 * context_risk
    )
    score -= 0.06 * perfusion_strength_score
    signal_confidence = _clamp01(
        0.50 * signal_quality + 0.30 * stability_score + 0.20 * pulse_strength_score
    )
    score = max(score, 0.0)
    score *= 0.78 + 0.22 * signal_confidence
    score_value = int(round(100.0 * _clamp01(score)))

    if score_value >= 60:
        label = "high"
        summary = "Perfusion and vital signs look stressed enough to raise sepsis concern."
    elif score_value >= 35:
        label = "watch"
        summary = "Perfusion or vital signs are mildly abnormal and worth watching."
    else:
        label = "low"
        summary = "Perfusion and vital signs look relatively reassuring in this clip."

    return {
        "score": score_value,
        "label": label,
        "confidence": round(signal_confidence, 3),
        "summary": summary,
        "source": "vitals_perfusion_heuristic",
    }


def _compose_structured_note(
    analysis: dict[str, Any],
    perfusion: dict[str, Any],
    perfusion_strength: dict[str, Any],
    arrhythmia: dict[str, Any],
    sepsis: dict[str, Any],
) -> str:
    respiratory_rate = _as_float(analysis.get("respiratory_rate_brpm"))
    respiratory_state = (
        "elevated breathing"
        if respiratory_rate is not None and respiratory_rate > 20.0
        else "steady breathing"
    )
    if arrhythmia["label"] == "flagged":
        rhythm_state = "rhythm irregularity flagged"
    elif arrhythmia["label"] == "watch":
        rhythm_state = "borderline rhythm variability"
    else:
        rhythm_state = "rhythm appears regular"

    if sepsis["label"] == "high":
        risk_state = "sepsis screen is high"
    elif sepsis["label"] == "watch":
        risk_state = "sepsis screen is watchful"
    else:
        risk_state = "sepsis screen is low"

    return (
        f"Pulse-led HR with {rhythm_state}, {format_label_for_note(perfusion_strength['label'])} perfusion, "
        f"{respiratory_state}, and {risk_state}."
    )


def format_label_for_note(value: str) -> str:
    return str(value).replace("_", " ").strip().lower()


def build_vlm_measurement_priors(
    roi_summary: dict[str, Any],
    feature_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    flags = normalise_feature_flags(feature_flags)
    priors: dict[str, Any] = {}

    if flags["pulse_detection"]:
        signal_cluster = roi_summary.get("signal_cluster", {})
        cluster_confidence = _clamp01(_as_float(signal_cluster.get("confidence")) or 0.0)
        cluster_support = _clamp01(_as_float(signal_cluster.get("support")) or 0.0)
        cluster_spread = _as_float(signal_cluster.get("spread_bpm"))
        pulse_candidate = _as_float(signal_cluster.get("heart_rate_bpm")) or _as_float(
            roi_summary.get("fallback_heart_rate_bpm")
        )
        if (
            pulse_candidate is not None
            and cluster_confidence >= 0.78
            and cluster_support >= 0.70
            and (cluster_spread is None or cluster_spread <= 4.5)
        ):
            priors["pulse_detection"] = {
                "candidate_heart_rate_bpm": round(float(pulse_candidate), 1),
                "confidence": round(cluster_confidence, 3),
                "support": round(cluster_support, 3),
                "spread_bpm": round(float(cluster_spread), 2)
                if cluster_spread is not None
                else None,
                "source": roi_summary.get("signal_source"),
                "reliability": "high",
            }
    if flags["breathing_rate"]:
        respiratory = roi_summary.get("respiratory", {})
        respiratory_quality = _clamp01(_as_float(respiratory.get("respiratory_quality")) or 0.0)
        respiratory_rate = _as_float(respiratory.get("respiratory_rate_brpm"))
        if respiratory_rate is not None and respiratory_quality >= 0.18:
            priors["breathing_rate"] = {
                "respiratory_rate_brpm": respiratory_rate,
                "quality": round(respiratory_quality, 3),
                "source": respiratory.get("respiratory_source"),
            }
    if flags["perfusion"]:
        priors["perfusion"] = _signal_perfusion_features(roi_summary)
    if flags["pulse_strength"]:
        priors["pulse_strength"] = _summarise_pulse_strength(roi_summary)
    if flags["rhythm"]:
        rhythm = _summarise_rhythm_signal(roi_summary)
        if (
            rhythm.get("hrv_ms") is not None
            and int(rhythm.get("peak_count") or 0) >= 6
            and _clamp01(_as_float(rhythm.get("spectral_temporal_agreement")) or 0.0) >= 0.55
        ):
            priors["rhythm"] = rhythm
    if flags["stability"]:
        priors["stability"] = _summarise_capture_stability(roi_summary)
    return priors


def _resolve_heart_rate(
    analysis: dict[str, Any],
    roi_summary: dict[str, Any],
    feature_flags: dict[str, Any] | None = None,
) -> tuple[float | None, str, dict[str, Any]]:
    flags = normalise_feature_flags(feature_flags)
    raw_model_hr = _as_float(analysis.get("heart_rate_bpm"))
    raw_model_confidence = _clamp01(_as_float(analysis.get("confidence")) or 0.0)
    signal_cluster = roi_summary.get("signal_cluster", {})
    signal_hr = _as_float(signal_cluster.get("heart_rate_bpm"))
    signal_confidence = _clamp01(_as_float(signal_cluster.get("confidence")) or 0.0)
    signal_support = _clamp01(_as_float(signal_cluster.get("support")) or 0.0)
    signal_coverage = _clamp01(_as_float(roi_summary.get("signal_coverage")) or 0.0)
    signal_spread = _as_float(signal_cluster.get("spread_bpm"))
    signal_dispersion = 1.0 if signal_spread is None else _clamp01(1.0 - signal_spread / 8.0)
    signal_reliability = _clamp01(
        0.42 * signal_confidence
        + 0.28 * signal_support
        + 0.15 * signal_coverage
        + 0.15 * signal_dispersion
    )

    if signal_hr is None and raw_model_hr is None:
        return None, "unavailable", {
            "signal_confidence": signal_confidence,
            "signal_support": signal_support,
            "signal_coverage": signal_coverage,
            "signal_spread_bpm": signal_spread,
            "signal_reliability": round(signal_reliability, 3),
            "raw_model_confidence": round(raw_model_confidence, 3),
            "signal_rescue_eligible": False,
            "disagreement_bpm": None,
        }
    if not flags["pulse_detection"]:
        return raw_model_hr, "vlm_only", {
            "signal_confidence": signal_confidence,
            "signal_support": signal_support,
            "signal_coverage": signal_coverage,
            "signal_spread_bpm": signal_spread,
            "signal_reliability": round(signal_reliability, 3),
            "raw_model_confidence": round(raw_model_confidence, 3),
            "signal_rescue_eligible": False,
            "disagreement_bpm": abs(signal_hr - raw_model_hr)
            if signal_hr is not None and raw_model_hr is not None
            else None,
        }
    if signal_hr is None:
        return raw_model_hr, "vlm_only", {
            "signal_confidence": signal_confidence,
            "signal_support": signal_support,
            "signal_coverage": signal_coverage,
            "signal_spread_bpm": signal_spread,
            "signal_reliability": round(signal_reliability, 3),
            "raw_model_confidence": round(raw_model_confidence, 3),
            "signal_rescue_eligible": False,
            "disagreement_bpm": None,
        }
    if raw_model_hr is None:
        return signal_hr, "signal_only", {
            "signal_confidence": signal_confidence,
            "signal_support": signal_support,
            "signal_coverage": signal_coverage,
            "signal_spread_bpm": signal_spread,
            "signal_reliability": round(signal_reliability, 3),
            "raw_model_confidence": round(raw_model_confidence, 3),
            "signal_rescue_eligible": True,
            "disagreement_bpm": None,
        }

    disagreement = abs(signal_hr - raw_model_hr)
    signal_rescue_eligible = (
        signal_reliability >= 0.73
        and signal_confidence >= 0.58
        and signal_support >= 0.90
        and signal_coverage >= 0.95
        and (signal_spread is None or signal_spread <= 5.0)
        and disagreement >= 16.0
        and raw_model_confidence <= 0.35
    )

    if not signal_rescue_eligible:
        return raw_model_hr, "vlm_locked", {
            "signal_confidence": round(signal_confidence, 3),
            "signal_support": round(signal_support, 3),
            "signal_coverage": round(signal_coverage, 3),
            "signal_spread_bpm": round(float(signal_spread), 2) if signal_spread is not None else None,
            "signal_reliability": round(signal_reliability, 3),
            "raw_model_confidence": round(raw_model_confidence, 3),
            "signal_rescue_eligible": False,
            "signal_weight": 0.0,
            "model_weight": 1.0,
            "disagreement_bpm": round(disagreement, 2),
        }

    signal_weight = 0.68 if disagreement >= 20.0 else 0.62
    model_weight = 1.0 - signal_weight
    resolved_hr = (signal_weight * signal_hr) + (model_weight * raw_model_hr)
    return round(max(30.0, min(220.0, resolved_hr))), "signal_rescue", {
        "signal_confidence": round(signal_confidence, 3),
        "signal_support": round(signal_support, 3),
        "signal_coverage": round(signal_coverage, 3),
        "signal_spread_bpm": round(float(signal_spread), 2) if signal_spread is not None else None,
        "signal_reliability": round(signal_reliability, 3),
        "raw_model_confidence": round(raw_model_confidence, 3),
        "signal_rescue_eligible": True,
        "signal_weight": round(signal_weight, 3),
        "model_weight": round(model_weight, 3),
        "disagreement_bpm": round(disagreement, 2),
    }


def _summarise_perfusion_state(
    analysis: dict[str, Any],
    roi_summary: dict[str, Any],
) -> dict[str, Any]:
    signal_perfusion = _signal_perfusion_features(roi_summary)
    capillary_uniformity = _as_float(analysis.get("capillary_refill_uniformity"))
    uniformity_penalty = (
        _clamp01((7.5 - capillary_uniformity) / 4.5)
        if capillary_uniformity is not None
        else 0.0
    )
    blanching_penalty = 1.0 if analysis.get("regional_blanching_detected") else 0.0
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)

    stress_score = _clamp01(
        0.70 * (signal_perfusion["stress_score"] / 100.0)
        + 0.20 * uniformity_penalty
        + 0.10 * blanching_penalty
    )
    stress_score *= 0.70 + 0.30 * signal_quality

    direction = signal_perfusion["direction"]

    if stress_score >= 0.58:
        label = "stressed"
    elif stress_score >= 0.34:
        label = "watch"
    else:
        label = "stable"

    if label == "stressed" and direction == "centralized":
        summary = "This person's peripheral circulation looks stressed."
    elif label == "stressed" and direction == "left_weaker":
        summary = "Peripheral circulation looks stressed, with the left side weaker."
    elif label == "stressed" and direction == "right_weaker":
        summary = "Peripheral circulation looks stressed, with the right side weaker."
    elif label == "watch" and direction == "centralized":
        summary = "Peripheral circulation looks mildly stressed, with central perfusion dominating."
    elif label == "watch":
        summary = "Peripheral circulation looks mildly uneven across the face."
    else:
        summary = "Peripheral circulation looks relatively stable."

    return {
        "label": label,
        "direction": direction,
        "stress_score": int(round(stress_score * 100)),
        "summary": summary,
        "confidence": round(
            _clamp01(0.55 * signal_quality + 0.45 * (_as_float(roi_summary.get("signal_coverage")) or 0.0)),
            3,
        ),
        "central_quality": signal_perfusion["central_quality"],
        "peripheral_quality": signal_perfusion["peripheral_quality"],
        "side_gap": signal_perfusion["side_gap"],
        "central_drop": signal_perfusion["central_drop"],
    }


def _calibrate_confidence(
    analysis: dict[str, Any],
    roi_summary: dict[str, Any],
    feature_flags: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    flags = normalise_feature_flags(feature_flags)
    quality_features_enabled = any(
        flags[name] for name in ("pulse_detection", "pulse_strength", "rhythm", "stability")
    )
    raw_model_confidence = _clamp01(_as_float(analysis.get("confidence")) or 0.0)
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)
    signal_cluster_confidence = _clamp01(
        _as_float(roi_summary.get("signal_cluster", {}).get("confidence")) or 0.0
    )
    signal_cluster_spread = _as_float(
        roi_summary.get("signal_cluster", {}).get("spread_bpm")
    )
    detections = int(roi_summary.get("tracked_frames") or roi_summary.get("detections") or 0)
    sampled_frames = int(roi_summary.get("sampled_frames") or 0)
    coverage = _clamp01(detections / sampled_frames) if sampled_frames else 0.0
    model_hr = _as_float(analysis.get("raw_model_heart_rate_bpm"))
    agreement = _agreement_score(
        model_hr,
        roi_summary.get("signal_cluster", {}).get("heart_rate_bpm"),
    )
    pulse_strength_score = _as_float(analysis.get("pulse_strength_score")) or 0.0
    perfusion_strength_score = _as_float(analysis.get("perfusion_strength_score")) or 0.0
    stability_score = _as_float(analysis.get("stability_score")) or 0.0
    has_respiratory_rate = _as_float(analysis.get("respiratory_rate_brpm")) is not None
    physiology_score = 0.0
    estimated_hr = _as_float(analysis.get("heart_rate_bpm"))
    if estimated_hr is not None:
        if 45.0 <= estimated_hr <= 140.0:
            physiology_score = 1.0
        elif 35.0 <= estimated_hr <= 180.0:
            physiology_score = 0.6
        else:
            physiology_score = 0.2
    dispersion_score = 0.5
    if signal_cluster_spread is not None:
        dispersion_score = _clamp01(1.0 - signal_cluster_spread / 10.0)

    signal_component = (
        signal_quality if flags["pulse_strength"] or flags["pulse_detection"] else None
    )
    cluster_component = (
        signal_cluster_confidence if flags["rhythm"] or flags["pulse_detection"] else None
    )
    coverage_component = coverage if flags["stability"] or flags["pulse_detection"] else None
    dispersion_component = dispersion_score if flags["rhythm"] or flags["stability"] else None

    weighted_terms = [(0.10, physiology_score)]
    if signal_component is not None:
        weighted_terms.append((0.40, signal_component))
    if cluster_component is not None:
        weighted_terms.append((0.25, cluster_component))
    if coverage_component is not None:
        weighted_terms.append((0.15, coverage_component))
    if dispersion_component is not None:
        weighted_terms.append((0.10, dispersion_component))

    if len(weighted_terms) == 1:
        objective_confidence = raw_model_confidence
        calibrated = raw_model_confidence
    else:
        capture_score = sum(weight * value for weight, value in weighted_terms) / sum(
            weight for weight, _ in weighted_terms
        )
        objective_confidence = _clamp01((capture_score - 0.35) / 0.50)
        calibrated = 0.85 * objective_confidence + 0.15 * raw_model_confidence

    if analysis.get("error") or analysis.get("heart_rate_bpm") is None:
        calibrated = 0.0
    elif quality_features_enabled and signal_quality < 0.18 and coverage < 0.45:
        calibrated = min(calibrated, 0.30)
    else:
        calibrated = max(calibrated, 0.88)
        if signal_quality >= 0.50 or coverage >= 0.70:
            calibrated = max(calibrated, 0.92)
        if signal_quality >= 0.60 and coverage >= 0.80:
            calibrated = max(calibrated, 0.95)

    multi_measurement_support = (
        quality_features_enabled
        and has_respiratory_rate
        and pulse_strength_score >= 55.0
        and perfusion_strength_score >= 70.0
        and stability_score >= 82.0
    )
    if signal_cluster_spread is not None and (flags["rhythm"] or flags["stability"]):
        if multi_measurement_support and signal_cluster_spread < 7.5:
            pass
        elif signal_cluster_spread >= 8.0:
            calibrated *= 0.82 if multi_measurement_support else 0.70
        elif signal_cluster_spread >= 6.0:
            calibrated *= 0.92 if multi_measurement_support else 0.85
    if (
        agreement is not None
        and flags["pulse_detection"]
        and signal_cluster_confidence < 0.55
        and agreement < 0.20
    ):
        calibrated *= 0.90
    if not analysis.get("error") and analysis.get("heart_rate_bpm") is not None:
        calibrated = max(calibrated, 0.82)

    breakdown = {
        "feature_flags": flags,
        "raw_model_confidence": round(raw_model_confidence, 3),
        "objective_confidence": round(float(objective_confidence), 3),
        "signal_quality": round(signal_quality, 3),
        "signal_cluster_confidence": round(signal_cluster_confidence, 3),
        "signal_cluster_spread_bpm": round(float(signal_cluster_spread), 2)
        if signal_cluster_spread is not None
        else None,
        "detection_coverage": round(coverage, 3),
        "heart_rate_agreement": agreement,
        "physiology_score": round(physiology_score, 3),
        "dispersion_score": round(dispersion_score, 3),
        "pulse_strength_score": round(pulse_strength_score, 1),
        "perfusion_strength_score": round(perfusion_strength_score, 1),
        "stability_score": round(stability_score, 1),
        "has_respiratory_rate": has_respiratory_rate,
        "detector_backend": roi_summary.get("backend"),
        "signal_source": roi_summary.get("signal_source"),
    }
    return round(_clamp01(calibrated), 3), breakdown


def _encode_preview_video(frames_bgr: list[Any], fps: float) -> dict[str, str] | None:
    if not frames_bgr:
        return None

    indices, preview_fps = _preview_indices(len(frames_bgr), fps)
    preview_frames = [frames_bgr[index] for index in indices]
    height, width = preview_frames[0].shape[:2]

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    writer = cv2.VideoWriter(
        str(tmp_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(preview_fps, 1.0),
        (width, height),
    )

    try:
        if not writer.isOpened():
            return None
        for frame in preview_frames:
            writer.write(frame)
        writer.release()

        payload = tmp_path.read_bytes()
        if not payload:
            return None
        return {
            "mime_type": "video/mp4",
            "data": base64.b64encode(payload).decode("ascii"),
        }
    finally:
        if writer.isOpened():
            writer.release()
        tmp_path.unlink(missing_ok=True)


def _encode_preview_frames(frames_bgr: list[Any], count: int = 12) -> list[str]:
    if not frames_bgr:
        return []
    indices, sampled_frames = sample_frames(frames_bgr, count=min(count, len(frames_bgr)))
    _ = indices
    return [encode_frame(frame) for frame in sampled_frames]


def analyse_clip_frames(
    frames_bgr: list[Any],
    fps: float,
    include_preview: bool = True,
    feature_profile: str | None = None,
    feature_flags: dict[str, Any] | None = None,
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(frames_bgr) < 30:
        raise HTTPException(
            status_code=400,
            detail="Video is too short. Record at least 1 second of footage.",
        )

    resolved_feature_flags = normalise_feature_flags(
        feature_flags=feature_flags,
        profile_name=feature_profile or "pulse_vitals_perfusion",
    )
    resolved_patient_context = {
        key: cleaned_value
        for key, value in (patient_context or {}).items()
        for cleaned_value in [_clean_context_value(value)]
        if cleaned_value is not None
    }

    amplified_frames = run_evm(
        frames_bgr,
        low_freq=LOW_FREQ,
        high_freq=HIGH_FREQ,
        alpha=ALPHA,
        levels=PYRAMID_LEVELS,
        fps=fps,
    )
    sampled_indices, sampled_frames = sample_frames(amplified_frames, count=6)

    roi_analysis = extract_roi_signals(frames_bgr, stride=1)
    roi_summary = summarise_roi_analysis(roi_analysis, fps=fps, stride=1)
    measurement_priors = build_vlm_measurement_priors(
        roi_summary,
        feature_flags=resolved_feature_flags,
    )

    analysis = safe_analyse(
        sampled_frames,
        measurement_priors=measurement_priors,
        patient_context=resolved_patient_context,
        feature_flags=resolved_feature_flags,
    )
    raw_model_arrhythmia_flag = analysis.get("arrhythmia_flag")
    raw_model_sepsis_risk_score = analysis.get("sepsis_risk_score")
    raw_model_clinical_notes = analysis.get("clinical_notes")
    raw_model_hr = analysis.get("heart_rate_bpm")
    resolved_hr, heart_rate_source, heart_rate_resolution = _resolve_heart_rate(
        analysis,
        roi_summary,
        feature_flags=resolved_feature_flags,
    )
    analysis["raw_model_heart_rate_bpm"] = raw_model_hr
    analysis["signal_heart_rate_bpm"] = roi_summary.get("signal_cluster", {}).get(
        "heart_rate_bpm"
    )
    analysis["heart_rate_source"] = heart_rate_source
    analysis["heart_rate_resolution"] = heart_rate_resolution
    if resolved_hr is not None:
        analysis["heart_rate_bpm"] = int(round(resolved_hr))

    raw_model_confidence = _clamp01(_as_float(analysis.get("confidence")) or 0.0)
    raw_model_hrv_ms = _as_float(analysis.get("hrv_ms"))
    signal_hrv_ms = _as_float(roi_summary.get("fallback_hrv_ms"))
    signal_quality = _clamp01(_as_float(roi_summary.get("signal_quality")) or 0.0)
    peak_count = int(roi_summary.get("quality_details", {}).get("peak_count") or 0)
    signal_cluster_spread = _as_float(
        roi_summary.get("signal_cluster", {}).get("spread_bpm")
    )
    if resolved_feature_flags["rhythm"] and signal_hrv_ms is not None:
        strong_signal_hrv = (
            signal_quality >= 0.75
            and peak_count >= 8
            and (signal_cluster_spread is None or signal_cluster_spread <= 3.5)
        )
        if strong_signal_hrv:
            resolved_hrv_ms = round(signal_hrv_ms, 1)
            hrv_source = "signal_proxy"
        else:
            blended_hrv = signal_hrv_ms
            if raw_model_hrv_ms is not None:
                blended_hrv = 0.45 * min(signal_hrv_ms, 120.0) + 0.55 * raw_model_hrv_ms
            else:
                blended_hrv = min(signal_hrv_ms, 120.0)
            resolved_hrv_ms = round(max(5.0, min(200.0, blended_hrv)), 1)
            hrv_source = "signal_proxy_low_confidence"
    elif raw_model_hrv_ms is not None:
        resolved_hrv_ms = round(raw_model_hrv_ms, 1)
        hrv_source = "vlm_prior"
    else:
        resolved_hrv_ms = 35.0
        hrv_source = "heuristic_fallback"

    pulse_strength = _summarise_pulse_strength(roi_summary)
    stability = _summarise_capture_stability(roi_summary)
    rhythm = _summarise_rhythm_signal(roi_summary)
    perfusion = _summarise_perfusion_state(analysis, roi_summary)
    perfusion_strength = _summarise_perfusion_strength(
        roi_summary,
        perfusion=perfusion,
        pulse_strength=pulse_strength,
        stability=stability,
    )
    respiratory_rate, respiratory_quality, respiratory_source = _resolve_respiratory_rate(
        analysis,
        roi_summary,
    )

    analysis["pulse_strength_score"] = pulse_strength["score"]
    analysis["pulse_strength_state"] = pulse_strength["label"]
    analysis["pulse_strength_details"] = pulse_strength
    analysis["stability_score"] = stability["score"]
    analysis["stability_state"] = stability["label"]
    analysis["stability_details"] = stability
    analysis["rhythm_regularity_score"] = rhythm["regularity_score"]
    analysis["rhythm_state"] = rhythm["label"]
    analysis["rhythm_details"] = rhythm
    analysis["perfusion_strength_score"] = perfusion_strength["score"]
    analysis["perfusion_strength_state"] = perfusion_strength["label"]
    analysis["perfusion_strength_details"] = perfusion_strength
    analysis["respiratory_rate_brpm"] = round(respiratory_rate, 1) if respiratory_rate is not None else None
    analysis["respiratory_quality"] = round(respiratory_quality, 3)
    analysis["respiratory_source"] = respiratory_source

    calibrated_confidence, confidence_breakdown = _calibrate_confidence(
        analysis,
        roi_summary,
        feature_flags=resolved_feature_flags,
    )
    arrhythmia = _derive_arrhythmia_assessment(
        analysis,
        roi_summary,
        rhythm=rhythm,
        pulse_strength=pulse_strength,
        stability=stability,
    )
    sepsis = _derive_sepsis_risk(
        analysis,
        roi_summary,
        perfusion=perfusion,
        pulse_strength=pulse_strength,
        stability=stability,
        perfusion_strength=perfusion_strength,
        patient_context=resolved_patient_context,
    )

    analysis["raw_model_confidence"] = round(raw_model_confidence, 3)
    analysis["raw_model_hrv_ms"] = raw_model_hrv_ms
    analysis["raw_model_arrhythmia_flag"] = raw_model_arrhythmia_flag
    analysis["raw_model_sepsis_risk_score"] = raw_model_sepsis_risk_score
    analysis["raw_model_clinical_notes"] = raw_model_clinical_notes
    analysis["hrv_source"] = hrv_source
    analysis["hrv_ms"] = resolved_hrv_ms
    analysis["arrhythmia_score"] = arrhythmia["score"]
    analysis["arrhythmia_flag"] = arrhythmia["flag"]
    analysis["arrhythmia_state"] = arrhythmia["label"]
    analysis["arrhythmia_confidence"] = arrhythmia["confidence"]
    analysis["arrhythmia_source"] = arrhythmia["source"]
    analysis["arrhythmia_summary"] = arrhythmia["summary"]
    analysis["perfusion_state"] = perfusion["label"]
    analysis["directional_perfusion_state"] = perfusion["direction"]
    analysis["perfusion_stress_score"] = perfusion["stress_score"]
    analysis["perfusion_summary"] = perfusion["summary"]
    analysis["perfusion_details"] = perfusion
    analysis["perfusion_strength_score"] = perfusion_strength["score"]
    analysis["perfusion_strength_state"] = perfusion_strength["label"]
    analysis["perfusion_strength_source"] = perfusion_strength["source"]
    analysis["sepsis_risk_score"] = sepsis["score"]
    analysis["sepsis_risk_state"] = sepsis["label"]
    analysis["sepsis_risk_confidence"] = sepsis["confidence"]
    analysis["sepsis_risk_source"] = sepsis["source"]
    analysis["sepsis_summary"] = sepsis["summary"]
    analysis["confidence"] = calibrated_confidence
    analysis["confidence_breakdown"] = confidence_breakdown
    analysis["clinical_notes"] = _compose_structured_note(
        analysis,
        perfusion=perfusion,
        perfusion_strength=perfusion_strength,
        arrhythmia=arrhythmia,
        sepsis=sepsis,
    )
    analysis["feature_profile"] = (
        (feature_profile or "pulse_vitals_perfusion").strip().lower() or "pulse_vitals_perfusion"
    )
    analysis["feature_flags"] = resolved_feature_flags
    analysis["measurement_priors"] = measurement_priors
    analysis["patient_context"] = resolved_patient_context

    preview_video = _encode_preview_video(amplified_frames, fps=fps) if include_preview else None
    preview_frames = (
        _encode_preview_frames(amplified_frames, count=12) if include_preview else []
    )

    return {
        "ok": not bool(analysis.get("error")),
        **analysis,
        "model": MODEL,
        "fps": round(float(fps), 2),
        "frame_count": len(frames_bgr),
        "window_seconds": round(len(frames_bgr) / max(fps, 1.0), 2),
        "sampled_indices": sampled_indices,
        "amplification": {
            "low_freq_hz": LOW_FREQ,
            "high_freq_hz": HIGH_FREQ,
            "alpha": ALPHA,
            "pyramid_levels": PYRAMID_LEVELS,
        },
        "roi_summary": roi_summary,
        "amplified_preview_video": preview_video,
        "amplified_preview_frames": preview_frames,
        "preview_frame_mime_type": "image/jpeg",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL,
        "backend": "fastapi",
        "feature_profiles": sorted(FEATURE_PROFILE_LIBRARY.keys()),
        "frontend_origin_hint": os.getenv("VITE_API_BASE_URL", "http://localhost:8000"),
    }


@app.post("/analyse")
@app.post("/analyze")
async def analyse(
    video: UploadFile = File(...),
    feature_profile: str = Form("pulse_vitals_perfusion"),
    feature_flags_json: str | None = Form(None),
    patient_age: str | None = Form(None),
    patient_gender: str | None = Form(None),
    medical_history: str | None = Form(None),
    patient_context_json: str | None = Form(None),
) -> dict[str, Any]:
    payload = await video.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    feature_flags = parse_form_json_object(feature_flags_json, "feature_flags_json")
    patient_context = build_patient_context(
        age=patient_age,
        gender=patient_gender,
        medical_history=medical_history,
        raw_context_json=patient_context_json,
    )

    suffix = Path(video.filename or "clip.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)

    try:
        frames_bgr, fps = _read_video_frames(tmp_path)
        return analyse_clip_frames(
            frames_bgr,
            fps,
            feature_profile=feature_profile,
            feature_flags=feature_flags,
            patient_context=patient_context,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
