from __future__ import annotations

import base64
import json
import os
import re
from typing import Any, Sequence

import cv2
from dotenv import load_dotenv
from openai import APIError, OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4")

SYSTEM_PROMPT = """You are analysing 6 sequential frames from an Eulerian Video Magnification pipeline.
The colour pulsing visible in each frame is real capillary blood flow, amplified ~100x
from a standard 30fps webcam. Green channel intensity correlates with haemoglobin light
absorption; the pulse timing encodes the cardiac cycle.

Analyse the spatiotemporal colour pattern across all 6 frames and return ONLY a
JSON object. Begin your response with { and end with }.
Do not include any text, explanation, or markdown outside the JSON object."""

USER_PROMPT = """The 6 images in this request are evenly-spaced frames from a 10-second
Eulerian-amplified facial video. Analyse them and return this exact JSON schema:
{
  "heart_rate_bpm": <integer, 30-220>,
  "hrv_ms": <float, 5.0-200.0, RMSSD estimate in milliseconds>,
  "capillary_refill_uniformity": <float, 0.0-10.0, 10 = perfectly symmetric>,
  "regional_blanching_detected": <boolean>,
  "arrhythmia_flag": <boolean>,
  "sepsis_risk_score": <integer, 0-100>,
  "confidence": <float, 0.0-1.0, your confidence given signal quality>,
  "clinical_notes": <string, one sentence, plain English, max 20 words>
}

If the signal is too noisy, set confidence below 0.4 and still return all fields."""

FEATURE_GUIDANCE = {
    "pulse_detection": "Full-clip pulse estimation derived from facial color pulsatility.",
    "breathing_rate": "Full-clip breathing estimate derived from low-frequency facial color motion.",
    "perfusion": "Facial perfusion distribution and asymmetry summary derived from region-level blood flow quality.",
    "pulse_strength": "Pulse strength and signal quality summary derived from spectral pulse amplitude and SNR.",
    "rhythm": "Heartbeat regularity summary derived from beat timing consistency across the full clip.",
    "stability": "Capture stability summary derived from face tracking coverage and signal dispersion.",
}

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def encode_frame(frame_bgr: Any) -> str:
    """Encode a BGR numpy array to a base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Failed to JPEG-encode frame.")
    return base64.b64encode(buf).decode("utf-8")


def _build_prompt_text(
    measurement_priors: dict[str, Any] | None = None,
    patient_context: dict[str, Any] | None = None,
    feature_flags: dict[str, Any] | None = None,
) -> str:
    sections = [SYSTEM_PROMPT, USER_PROMPT]
    if feature_flags:
        enabled = [name for name, is_enabled in feature_flags.items() if is_enabled]
        if enabled:
            guidance = {
                name: FEATURE_GUIDANCE.get(name, "Measured support feature.")
                for name in enabled
            }
            sections.append(
                "Enabled support features from deterministic signal processing:\n"
                + json.dumps(guidance, indent=2, sort_keys=True)
            )
    if measurement_priors:
        sections.append(
            "Measured clip-level priors from the full video. Use them as soft evidence, "
            "especially for heart rate and signal quality. Do not ignore the frames, but do not "
            "hallucinate beyond these measurements. Treat pulse_detection as actionable only when "
            "it explicitly says reliability is high.\n"
            + json.dumps(measurement_priors, indent=2, sort_keys=True)
        )
    if patient_context:
        sections.append(
            "Patient context. Use this only as weak clinical context for risk framing; do not let it "
            "override the observed physiology.\n"
            + json.dumps(patient_context, indent=2, sort_keys=True)
        )
    return "\n\n".join(sections)


def build_content_blocks(
    frames_bgr: Sequence[Any],
    measurement_priors: dict[str, Any] | None = None,
    patient_context: dict[str, Any] | None = None,
    feature_flags: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the OpenAI Responses API content blocks for a multi-image request."""
    blocks: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": _build_prompt_text(
                measurement_priors=measurement_priors,
                patient_context=patient_context,
                feature_flags=feature_flags,
            ),
        }
    ]
    for frame in frames_bgr:
        blocks.append(
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{encode_frame(frame)}",
                "detail": "high",
            }
        )
    return blocks


def _extract_text_response(response: Any) -> str:
    raw = (getattr(response, "output_text", None) or "").strip()
    if not raw:
        raise ValueError("OpenAI returned no text content.")
    return raw


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise ValueError(f"Could not coerce {value!r} to bool.")


def analyse_frames(
    frames_bgr: Sequence[Any],
    measurement_priors: dict[str, Any] | None = None,
    patient_context: dict[str, Any] | None = None,
    feature_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyse 6 EVM frames and return physiologically clamped JSON."""
    if len(frames_bgr) != 6:
        raise ValueError(f"Expected exactly 6 frames, received {len(frames_bgr)}.")

    response = _get_client().responses.create(
        model=MODEL,
        temperature=0,
        max_output_tokens=512,
        input=[
            {
                "role": "user",
                "content": build_content_blocks(
                    frames_bgr,
                    measurement_priors=measurement_priors,
                    patient_context=patient_context,
                    feature_flags=feature_flags,
                ),
            }
        ],
    )

    raw = _extract_text_response(response)
    raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    data = json.loads(raw)

    data["heart_rate_bpm"] = max(30, min(220, int(data["heart_rate_bpm"])))
    data["hrv_ms"] = max(5.0, min(200.0, float(data["hrv_ms"])))
    data["sepsis_risk_score"] = max(0, min(100, int(data["sepsis_risk_score"])))
    data["capillary_refill_uniformity"] = max(
        0.0, min(10.0, float(data["capillary_refill_uniformity"]))
    )
    data["confidence"] = max(0.0, min(1.0, float(data["confidence"])))
    data["regional_blanching_detected"] = _coerce_bool(
        data["regional_blanching_detected"]
    )
    data["arrhythmia_flag"] = _coerce_bool(data["arrhythmia_flag"])
    data["clinical_notes"] = str(data["clinical_notes"]).strip()
    return data


def _fallback(error: str, note: str) -> dict[str, Any]:
    return {
        "error": error,
        "heart_rate_bpm": None,
        "hrv_ms": None,
        "capillary_refill_uniformity": None,
        "regional_blanching_detected": None,
        "arrhythmia_flag": None,
        "sepsis_risk_score": None,
        "confidence": 0.0,
        "clinical_notes": note,
    }


def safe_analyse(
    frames_bgr: Sequence[Any],
    measurement_priors: dict[str, Any] | None = None,
    patient_context: dict[str, Any] | None = None,
    feature_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a safe payload even when parsing or API calls fail."""
    try:
        return analyse_frames(
            frames_bgr,
            measurement_priors=measurement_priors,
            patient_context=patient_context,
            feature_flags=feature_flags,
        )
    except json.JSONDecodeError as exc:
        return _fallback(
            f"json_parse_failed: {exc}",
            "Signal analysis failed; please retry.",
        )
    except APIError as exc:
        return _fallback(
            f"api_error: {exc}",
            f"API error: {str(exc)[:60]}",
        )
    except (KeyError, TypeError, ValueError) as exc:
        return _fallback(
            f"invalid_response: {exc}",
            "Model response was incomplete; please retry.",
        )
    except Exception as exc:
        return _fallback(
            f"unexpected_error: {exc}",
            "Unexpected analysis error; please retry.",
        )
