from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

RGB_TO_YIQ = np.array(
    [
        [0.299, 0.587, 0.114],
        [0.596, -0.274, -0.322],
        [0.211, -0.523, 0.312],
    ],
    dtype=np.float32,
)
YIQ_TO_RGB = np.array(
    [
        [1.0, 0.956, 0.621],
        [1.0, -0.272, -0.647],
        [1.0, -1.106, 1.703],
    ],
    dtype=np.float32,
)

FOREHEAD = [10, 67, 69, 104, 108, 151]
LEFT_CHEEK = [205, 207, 187, 192, 214]
PERIORAL = [0, 11, 12, 13, 14, 17]
ROI_INDICES = {
    "forehead": FOREHEAD,
    "left_cheek": LEFT_CHEEK,
    "perioral": PERIORAL,
}
DEFAULT_SIGNAL_REGIONS = (
    "forehead",
    "left_cheek",
    "right_cheek",
    "midface",
    "perioral",
)

_face_mesh: Any | None = None
_face_mesh_error: str | None = None
_face_cascade: Any | None = None
_face_cascade_error: str | None = None


@dataclass
class RoiAnalysis:
    signals: dict[str, list[float]]
    rgb_signals: dict[str, list[list[float]]]
    detections: int
    sampled_frames: int
    tracked_frames: int
    backend: str
    error: str | None = None


def _get_face_mesh() -> Any:
    global _face_mesh, _face_mesh_error
    if _face_mesh_error:
        return None
    if _face_mesh is None:
        try:
            import mediapipe as mp

            _face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as exc:
            _face_mesh_error = str(exc)
            return None
    return _face_mesh


def _get_face_cascade() -> Any:
    global _face_cascade, _face_cascade_error
    if _face_cascade_error:
        return None
    if _face_cascade is None:
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                raise RuntimeError(f"Failed to load face cascade from {cascade_path}.")
            _face_cascade = cascade
        except Exception as exc:
            _face_cascade_error = str(exc)
            return None
    return _face_cascade


def _rgb_to_yiq(rgb: np.ndarray) -> np.ndarray:
    return np.einsum("...c,dc->...d", rgb, RGB_TO_YIQ)


def _yiq_to_rgb(yiq: np.ndarray) -> np.ndarray:
    return np.einsum("...c,dc->...d", yiq, YIQ_TO_RGB)


def _gaussian_level(image: np.ndarray, levels: int) -> np.ndarray:
    current = image
    for _ in range(levels):
        current = cv2.pyrDown(current)
    return current


def _bandpass(stack: np.ndarray, low_freq: float, high_freq: float, fps: float) -> np.ndarray:
    nyquist = fps / 2.0
    if nyquist <= 0:
        raise ValueError("FPS must be greater than 0.")

    low = max(low_freq / nyquist, 1e-4)
    high = min(high_freq / nyquist, 0.99)
    if not 0 < low < high < 1:
        raise ValueError("Bandpass frequencies are invalid for the detected FPS.")

    sos = butter(1, [low, high], btype="bandpass", output="sos")
    padlen = 3 * (2 * len(sos) + 1)
    if stack.shape[0] <= padlen:
        raise ValueError(
            "Video is too short for temporal filtering. Record a longer clip."
        )
    return sosfiltfilt(sos, stack, axis=0)


def run_evm(
    frames_bgr: Sequence[Any],
    low_freq: float = 0.4,
    high_freq: float = 4.0,
    alpha: float = 100.0,
    levels: int = 4,
    fps: float = 30.0,
) -> list[np.ndarray]:
    """Amplify subtle chrominance changes in a clip using a lightweight EVM pass."""
    if not frames_bgr:
        raise ValueError("No frames were provided to run_evm.")

    height, width = frames_bgr[0].shape[:2]
    rgb_frames = []
    for frame in frames_bgr:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Every frame must be a BGR image with 3 channels.")
        if frame.shape[:2] != (height, width):
            raise ValueError("All frames must share the same resolution.")
        rgb_frames.append(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        )

    yiq_frames = np.stack([_rgb_to_yiq(frame) for frame in rgb_frames], axis=0)
    chrom_pyramid = np.stack(
        [_gaussian_level(frame, levels)[..., 1:3] for frame in yiq_frames],
        axis=0,
    )

    filtered_chrom = _bandpass(chrom_pyramid, low_freq, high_freq, fps) * float(alpha)

    amplified_frames: list[np.ndarray] = []
    for original_yiq, delta_chrom in zip(yiq_frames, filtered_chrom):
        expanded_chrom = cv2.resize(
            delta_chrom,
            (width, height),
            interpolation=cv2.INTER_CUBIC,
        )
        amplified_yiq = original_yiq.copy()
        amplified_yiq[..., 1:3] += expanded_chrom
        amplified_rgb = np.clip(_yiq_to_rgb(amplified_yiq), 0.0, 1.0)
        amplified_bgr = cv2.cvtColor(
            (amplified_rgb * 255.0).astype(np.uint8),
            cv2.COLOR_RGB2BGR,
        )
        amplified_frames.append(amplified_bgr)

    return amplified_frames


def sample_frames(frames_bgr: Sequence[Any], count: int = 6) -> tuple[list[int], list[Any]]:
    if not frames_bgr:
        raise ValueError("No frames available to sample.")
    if count <= 0:
        raise ValueError("Sample count must be positive.")
    indices = np.linspace(0, len(frames_bgr) - 1, num=min(count, len(frames_bgr)))
    sampled_indices = np.rint(indices).astype(int).tolist()
    return sampled_indices, [frames_bgr[index] for index in sampled_indices]


def get_roi_mask(landmarks: Any, frame_shape: Sequence[int], indices: Sequence[int]) -> np.ndarray:
    h, w = frame_shape[:2]
    points = np.array(
        [(int(landmarks[index].x * w), int(landmarks[index].y * h)) for index in indices],
        dtype=np.int32,
    )
    hull = cv2.convexHull(points)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def _extract_face_patch(frame: Any) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    cascade = _get_face_cascade()
    if cascade is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    y0 = y + int(0.12 * h)
    y1 = y + int(0.38 * h)
    x0 = x + int(0.20 * w)
    x1 = x + int(0.80 * w)
    if y1 <= y0 or x1 <= x0:
        return None

    patch = frame[y0:y1, x0:x1, :]
    if patch.size == 0:
        return None
    return patch, (x, y, w, h)


def _crop_box(frame: Any, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(frame.shape[1], x1)
    y1 = min(frame.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = frame[y0:y1, x0:x1, :]
    return patch if patch.size else None


def _smooth_box(
    previous: tuple[int, int, int, int] | None,
    current: tuple[int, int, int, int] | None,
    blend: float = 0.30,
) -> tuple[int, int, int, int] | None:
    if current is None:
        return previous
    if previous is None:
        return current
    px, py, pw, ph = previous
    cx, cy, cw, ch = current
    inv = 1.0 - blend
    return (
        int(round(inv * px + blend * cx)),
        int(round(inv * py + blend * cy)),
        int(round(inv * pw + blend * cw)),
        int(round(inv * ph + blend * ch)),
    )


def _region_boxes_from_face_box(
    face_box: tuple[int, int, int, int],
) -> dict[str, tuple[int, int, int, int]]:
    x, y, w, h = face_box
    return {
        "forehead": (
            x + int(0.18 * w),
            y + int(0.10 * h),
            x + int(0.82 * w),
            y + int(0.30 * h),
        ),
        "left_cheek": (
            x + int(0.08 * w),
            y + int(0.36 * h),
            x + int(0.38 * w),
            y + int(0.68 * h),
        ),
        "right_cheek": (
            x + int(0.62 * w),
            y + int(0.36 * h),
            x + int(0.92 * w),
            y + int(0.68 * h),
        ),
        "midface": (
            x + int(0.20 * w),
            y + int(0.28 * h),
            x + int(0.80 * w),
            y + int(0.68 * h),
        ),
        "perioral": (
            x + int(0.30 * w),
            y + int(0.62 * h),
            x + int(0.70 * w),
            y + int(0.86 * h),
        ),
    }


def _extract_haar_fallback_signals(sampled_frames: Sequence[Any]) -> RoiAnalysis:
    signals = {name: [] for name in DEFAULT_SIGNAL_REGIONS}
    rgb_signals = {name: [] for name in DEFAULT_SIGNAL_REGIONS}
    detections = 0
    tracked_frames = 0
    last_face_box: tuple[int, int, int, int] | None = None

    for index, frame in enumerate(sampled_frames):
        detected_face_box: tuple[int, int, int, int] | None = None
        should_detect = last_face_box is None or index % 5 == 0
        if should_detect:
            patch_info = _extract_face_patch(frame)
            if patch_info is not None:
                _, detected_face_box = patch_info
                detections += 1
        face_box = _smooth_box(last_face_box, detected_face_box)
        if face_box is None:
            continue
        last_face_box = face_box
        tracked_frames += 1

        for name, box in _region_boxes_from_face_box(face_box).items():
            patch = _crop_box(frame, box)
            if patch is None:
                continue
            rgb_pixels = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).reshape(-1, 3)
            if rgb_pixels.size:
                rgb_mean = rgb_pixels.mean(axis=0).astype(np.float32)
                rgb_signals[name].append(
                    [float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])]
                )
            green_channel = patch[:, :, 1].astype(np.float32)
            if green_channel.size:
                signals[name].append(float(green_channel.mean()))

    error_parts = []
    if _face_mesh_error:
        error_parts.append(f"mediapipe_unavailable: {_face_mesh_error}")
    if _face_cascade_error:
        error_parts.append(f"haar_unavailable: {_face_cascade_error}")

    return RoiAnalysis(
        signals=signals,
        rgb_signals=rgb_signals,
        detections=detections,
        sampled_frames=len(sampled_frames),
        tracked_frames=tracked_frames,
        backend="haar_fallback",
        error="; ".join(error_parts) if error_parts else None,
    )


def extract_roi_signals(frames_bgr: Sequence[Any], stride: int = 1) -> RoiAnalysis:
    detector = _get_face_mesh()
    signals = {name: [] for name in DEFAULT_SIGNAL_REGIONS}
    rgb_signals = {name: [] for name in DEFAULT_SIGNAL_REGIONS}
    sampled_frames = list(frames_bgr[:: max(stride, 1)])
    if detector is None:
        return _extract_haar_fallback_signals(sampled_frames)

    detections = 0
    for frame in sampled_frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.process(rgb)
        if not result.multi_face_landmarks:
            continue

        detections += 1
        landmarks = result.multi_face_landmarks[0].landmark
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        green_channel = frame[:, :, 1].astype(np.float32)

        for name, indices in ROI_INDICES.items():
            mask = get_roi_mask(landmarks, frame.shape, indices)
            pixels = green_channel[mask > 0]
            if pixels.size:
                signals[name].append(float(pixels.mean()))
            rgb_pixels = rgb_frame[mask > 0]
            if rgb_pixels.size:
                rgb_mean = rgb_pixels.astype(np.float32).mean(axis=0)
                rgb_signals[name].append(
                    [float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])]
                )

    return RoiAnalysis(
        signals=signals,
        rgb_signals=rgb_signals,
        detections=detections,
        sampled_frames=len(sampled_frames),
        tracked_frames=detections,
        backend="mediapipe",
        error=None,
    )


def estimate_heart_rate_bpm(
    values: Sequence[float],
    fps: float,
    low_freq: float = 0.4,
    high_freq: float = 4.0,
) -> float | None:
    if fps <= 0 or len(values) < max(12, int(round(fps))):
        return None

    signal = np.asarray(values, dtype=np.float32)
    signal = signal - signal.mean()
    if np.allclose(signal, 0.0):
        return None

    filtered = _bandpass(signal[:, None], low_freq, high_freq, fps).squeeze(axis=1)
    spectrum = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(filtered.size, d=1.0 / fps)
    mask = (freqs >= low_freq) & (freqs <= high_freq)
    if not np.any(mask):
        return None

    masked_spectrum = spectrum[mask]
    peak_index = int(np.argmax(masked_spectrum))
    peak_freq = freqs[mask][peak_index]
    return round(float(peak_freq * 60.0), 1)


def _green_pulse_from_rgb(rgb_values: Sequence[Sequence[float]]) -> np.ndarray:
    rgb = np.asarray(rgb_values, dtype=np.float32)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("Expected an Nx3 RGB trace.")
    signal = rgb[:, 1] - 0.5 * rgb[:, 0] - 0.5 * rgb[:, 2]
    return signal - signal.mean()


def _chrom_pulse_from_rgb(
    rgb_values: Sequence[Sequence[float]],
    fps: float,
    window_seconds: float = 1.6,
) -> np.ndarray:
    rgb = np.asarray(rgb_values, dtype=np.float32) + 1e-6
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("Expected an Nx3 RGB trace.")

    window = max(8, int(round(window_seconds * fps)))
    if rgb.shape[0] < window:
        return _green_pulse_from_rgb(rgb_values)

    output = np.zeros(rgb.shape[0], dtype=np.float32)
    norm = np.zeros(rgb.shape[0], dtype=np.float32)
    step = max(1, window // 2)

    for start in range(0, rgb.shape[0] - window + 1, step):
        segment = rgb[start : start + window]
        normalized = segment / np.mean(segment, axis=0, keepdims=True) - 1.0
        x_signal = 3.0 * normalized[:, 0] - 2.0 * normalized[:, 1]
        y_signal = (
            1.5 * normalized[:, 0]
            + normalized[:, 1]
            - 1.5 * normalized[:, 2]
        )
        alpha = np.std(x_signal) / max(np.std(y_signal), 1e-6)
        chrom = x_signal - alpha * y_signal
        window_weights = np.hanning(window)
        output[start : start + window] += chrom * window_weights
        norm[start : start + window] += window_weights

    norm[norm == 0] = 1.0
    return output / norm


def _pos_pulse_from_rgb(
    rgb_values: Sequence[Sequence[float]],
    fps: float,
    window_seconds: float = 1.6,
) -> np.ndarray:
    rgb = np.asarray(rgb_values, dtype=np.float32) + 1e-6
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("Expected an Nx3 RGB trace.")

    window = max(8, int(round(window_seconds * fps)))
    if rgb.shape[0] < window:
        return _green_pulse_from_rgb(rgb_values)

    output = np.zeros(rgb.shape[0], dtype=np.float32)
    step = max(1, window // 2)
    projection = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], dtype=np.float32)

    for start in range(0, rgb.shape[0] - window + 1, step):
        segment = rgb[start : start + window].T
        normalized = segment / np.mean(segment, axis=1, keepdims=True)
        pos = projection @ normalized
        std_ratio = np.std(pos[0]) / max(np.std(pos[1]), 1e-6)
        pulse = pos[0] + std_ratio * pos[1]
        pulse = pulse - pulse.mean()
        output[start : start + window] += pulse * np.hanning(window)

    return output


def assess_pulse_quality(
    values: Sequence[float],
    fps: float,
    low_freq: float = 0.4,
    high_freq: float = 4.0,
) -> dict[str, Any]:
    if fps <= 0 or len(values) < max(12, int(round(fps))):
        return {
            "heart_rate_bpm": None,
            "hrv_ms": None,
            "quality": 0.0,
            "snr_db": None,
            "peak_ratio": None,
            "prominence_ratio": None,
            "harmonic_ratio": None,
            "peak_derived_hr_bpm": None,
            "spectral_temporal_agreement": None,
            "peak_count": 0,
            "sample_count": len(values),
        }

    signal = np.asarray(values, dtype=np.float32)
    centered = signal - signal.mean()
    if np.allclose(centered, 0.0):
        return {
            "heart_rate_bpm": None,
            "hrv_ms": None,
            "quality": 0.0,
            "snr_db": None,
            "peak_ratio": None,
            "prominence_ratio": None,
            "harmonic_ratio": None,
            "peak_derived_hr_bpm": None,
            "spectral_temporal_agreement": None,
            "peak_count": 0,
            "sample_count": int(signal.size),
        }

    filtered = _bandpass(centered[:, None], low_freq, high_freq, fps).squeeze(axis=1)
    power = np.abs(np.fft.rfft(filtered)) ** 2
    freqs = np.fft.rfftfreq(filtered.size, d=1.0 / fps)
    mask = (freqs >= low_freq) & (freqs <= high_freq)
    if not np.any(mask):
        return {
            "heart_rate_bpm": None,
            "hrv_ms": None,
            "quality": 0.0,
            "snr_db": None,
            "peak_ratio": None,
            "prominence_ratio": None,
            "harmonic_ratio": None,
            "peak_derived_hr_bpm": None,
            "spectral_temporal_agreement": None,
            "peak_count": 0,
            "sample_count": int(signal.size),
        }

    band_power = power[mask]
    band_freqs = freqs[mask]
    peak_index = int(np.argmax(band_power))
    peak_power = float(band_power[peak_index])
    total_power = float(band_power.sum())
    residual_power = max(total_power - peak_power, 1e-8)
    snr_db = 10.0 * np.log10(max(peak_power, 1e-8) / residual_power)
    peak_ratio = peak_power / max(total_power, 1e-8)
    baseline_power = float(np.median(band_power)) if band_power.size else 0.0
    prominence_ratio = peak_power / max(baseline_power, 1e-8)
    heart_rate_bpm = round(float(band_freqs[peak_index] * 60.0), 1)
    peak_frequency = float(band_freqs[peak_index])
    harmonic_power = 0.0
    for factor in (0.5, 2.0):
        harmonic_frequency = peak_frequency * factor
        if low_freq <= harmonic_frequency <= high_freq:
            harmonic_index = int(np.argmin(np.abs(band_freqs - harmonic_frequency)))
            harmonic_power = max(harmonic_power, float(band_power[harmonic_index]))
    harmonic_ratio = harmonic_power / max(peak_power, 1e-8)
    minimum_distance = max(
        1,
        int(round(0.45 * fps * 60.0 / max(heart_rate_bpm, 1.0))),
    )
    peaks, _ = find_peaks(
        filtered,
        distance=minimum_distance,
        prominence=max(float(filtered.std()) * 0.25, 1e-6),
    )
    hrv_ms = None
    peak_derived_hr_bpm = None
    if peaks.size >= 3:
        beat_intervals_ms = np.diff(peaks) / fps * 1000.0
        successive_deltas = np.diff(beat_intervals_ms)
        if successive_deltas.size:
            hrv_ms = float(np.sqrt(np.mean(successive_deltas**2)))
        peak_derived_hr_bpm = 60000.0 / float(np.mean(beat_intervals_ms))

    spectral_temporal_agreement = 0.35
    if peak_derived_hr_bpm is not None:
        spectral_temporal_agreement = float(
            np.exp(-((peak_derived_hr_bpm - heart_rate_bpm) / 18.0) ** 2)
        )

    quality = (
        0.30 * np.clip((peak_ratio - 0.16) / 0.24, 0.0, 1.0)
        + 0.20 * np.clip((snr_db + 2.0) / 8.0, 0.0, 1.0)
        + 0.20 * np.clip((prominence_ratio - 2.0) / 6.0, 0.0, 1.0)
        + 0.30 * spectral_temporal_agreement
    )
    quality *= 1.0 - 0.30 * np.clip((harmonic_ratio - 0.55) / 0.60, 0.0, 1.0)

    return {
        "heart_rate_bpm": heart_rate_bpm,
        "hrv_ms": round(float(np.clip(hrv_ms, 5.0, 200.0)), 1) if hrv_ms is not None else None,
        "quality": round(float(np.clip(quality, 0.0, 1.0)), 3),
        "snr_db": round(float(snr_db), 3),
        "peak_ratio": round(float(peak_ratio), 3),
        "prominence_ratio": round(float(prominence_ratio), 3),
        "harmonic_ratio": round(float(harmonic_ratio), 3),
        "peak_derived_hr_bpm": round(float(peak_derived_hr_bpm), 1)
        if peak_derived_hr_bpm is not None
        else None,
        "spectral_temporal_agreement": round(float(spectral_temporal_agreement), 3),
        "peak_count": int(peaks.size),
        "sample_count": int(signal.size),
    }


def _assess_periodic_rate(
    values: Sequence[float],
    fps: float,
    low_freq: float,
    high_freq: float,
) -> dict[str, Any]:
    if fps <= 0 or len(values) < max(18, int(round(4 * fps))):
        return {
            "rate_per_min": None,
            "quality": 0.0,
            "snr_db": None,
            "peak_ratio": None,
            "prominence_ratio": None,
            "sample_count": len(values),
        }

    signal = np.asarray(values, dtype=np.float32)
    centered = signal - signal.mean()
    if np.allclose(centered, 0.0):
        return {
            "rate_per_min": None,
            "quality": 0.0,
            "snr_db": None,
            "peak_ratio": None,
            "prominence_ratio": None,
            "sample_count": int(signal.size),
        }

    filtered = _bandpass(centered[:, None], low_freq, high_freq, fps).squeeze(axis=1)
    fft_size = max(
        int(2 ** np.ceil(np.log2(filtered.size))),
        int(2 ** np.ceil(np.log2(filtered.size * 8))),
    )
    power = np.abs(np.fft.rfft(filtered, n=fft_size)) ** 2
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / fps)
    mask = (freqs >= low_freq) & (freqs <= high_freq)
    if not np.any(mask):
        return {
            "rate_per_min": None,
            "quality": 0.0,
            "snr_db": None,
            "peak_ratio": None,
            "prominence_ratio": None,
            "sample_count": int(signal.size),
        }

    band_power = power[mask]
    band_freqs = freqs[mask]
    peak_index = int(np.argmax(band_power))
    peak_power = float(band_power[peak_index])
    total_power = float(band_power.sum())
    residual_power = max(total_power - peak_power, 1e-8)
    snr_db = 10.0 * np.log10(max(peak_power, 1e-8) / residual_power)
    peak_ratio = peak_power / max(total_power, 1e-8)
    baseline_power = float(np.median(band_power)) if band_power.size else 0.0
    prominence_ratio = peak_power / max(baseline_power, 1e-8)
    quality = (
        0.45 * np.clip((peak_ratio - 0.14) / 0.26, 0.0, 1.0)
        + 0.30 * np.clip((snr_db + 2.0) / 8.0, 0.0, 1.0)
        + 0.25 * np.clip((prominence_ratio - 1.8) / 5.0, 0.0, 1.0)
    )

    return {
        "rate_per_min": round(float(band_freqs[peak_index] * 60.0), 1),
        "quality": round(float(np.clip(quality, 0.0, 1.0)), 3),
        "snr_db": round(float(snr_db), 3),
        "peak_ratio": round(float(peak_ratio), 3),
        "prominence_ratio": round(float(prominence_ratio), 3),
        "sample_count": int(signal.size),
    }


def _respiratory_trace_from_rgb(rgb_values: Sequence[Sequence[float]]) -> np.ndarray:
    rgb = np.asarray(rgb_values, dtype=np.float32)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("Expected an Nx3 RGB trace.")
    green = rgb[:, 1] / np.maximum(rgb[:, 1].mean(), 1e-6)
    red = rgb[:, 0] / np.maximum(rgb[:, 0].mean(), 1e-6)
    blue = rgb[:, 2] / np.maximum(rgb[:, 2].mean(), 1e-6)
    trace = 0.55 * green + 0.25 * red - 0.20 * blue
    return trace - trace.mean()


def estimate_respiratory_rate(
    rgb_signals: dict[str, list[list[float]]],
    fps: float,
    primary_region: str | None = None,
    primary_method: str | None = None,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []

    for region_name in ("midface", "forehead", "left_cheek", "right_cheek"):
        rgb_values = rgb_signals.get(region_name, [])
        if len(rgb_values) < max(18, int(round(4 * fps))):
            continue
        details = _assess_periodic_rate(
            _respiratory_trace_from_rgb(rgb_values),
            fps=fps,
            low_freq=0.10,
            high_freq=0.50,
        )
        if details["rate_per_min"] is None:
            continue
        candidates.append(
            {
                **details,
                "region": region_name,
                "source": f"{region_name}:rgb_respiration",
                "weighted_quality": round(
                    float(details["quality"] * (1.05 if region_name == "midface" else 1.0)),
                    3,
                ),
            }
        )

    if primary_region and primary_method:
        rgb_values = rgb_signals.get(primary_region, [])
        if len(rgb_values) >= max(18, int(round(4 * fps))):
            pulse_builders = {
                "green": _green_pulse_from_rgb,
                "chrom": lambda values: _chrom_pulse_from_rgb(values, fps=fps),
                "pos": lambda values: _pos_pulse_from_rgb(values, fps=fps),
            }
            builder = pulse_builders.get(primary_method)
            if builder is not None:
                pulse_signal = np.asarray(builder(rgb_values), dtype=np.float32)
                pulse_band = _bandpass(pulse_signal[:, None], 0.7, 3.0, fps).squeeze(axis=1)
                envelope = np.abs(hilbert(pulse_band))
                details = _assess_periodic_rate(
                    envelope,
                    fps=fps,
                    low_freq=0.10,
                    high_freq=0.50,
                )
                if details["rate_per_min"] is not None:
                    candidates.append(
                        {
                            **details,
                            "region": primary_region,
                            "source": f"{primary_region}:{primary_method}_envelope",
                            "weighted_quality": round(float(details["quality"] * 1.08), 3),
                        }
                    )

    if not candidates:
        return {
            "respiratory_rate_brpm": None,
            "respiratory_quality": 0.0,
            "respiratory_source": None,
            "candidates": [],
        }

    best = max(candidates, key=lambda item: item["weighted_quality"])
    return {
        "respiratory_rate_brpm": best["rate_per_min"],
        "respiratory_quality": best["quality"],
        "respiratory_source": best["source"],
        "candidates": [
            {
                "source": item["source"],
                "rate_per_min": item["rate_per_min"],
                "weighted_quality": item["weighted_quality"],
            }
            for item in sorted(
                candidates,
                key=lambda item: item["weighted_quality"],
                reverse=True,
            )[:4]
        ],
    }


def _region_method_candidates(
    rgb_values: Sequence[Sequence[float]],
    fps: float,
    region_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    methods = {
        "green": _green_pulse_from_rgb(rgb_values),
        "chrom": _chrom_pulse_from_rgb(rgb_values, fps=fps),
        "pos": _pos_pulse_from_rgb(rgb_values, fps=fps),
    }
    method_priors = {"green": 0.55, "chrom": 0.95, "pos": 1.05}
    region_priors = {
        "forehead": 1.0,
        "left_cheek": 1.0,
        "right_cheek": 1.0,
        "midface": 0.95,
        "perioral": 0.35,
    }
    method_details: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []

    for method_name, pulse_signal in methods.items():
        details = assess_pulse_quality(pulse_signal, fps=fps)
        weighted_quality = _clip01(
            details["quality"]
            * method_priors[method_name]
            * region_priors.get(region_name, 0.75)
        )
        method_payload = {
            **details,
            "method": method_name,
            "region": region_name,
            "weighted_quality": round(weighted_quality, 3),
        }
        method_details[method_name] = method_payload
        if (
            details["heart_rate_bpm"] is not None
            and 45.0 <= float(details["heart_rate_bpm"]) <= 180.0
        ):
            candidates.append(method_payload)

    best_method_name, best_method = max(
        method_details.items(),
        key=lambda item: item[1]["weighted_quality"],
    )
    best_payload = {**best_method, "best_method": best_method_name}
    return best_payload, candidates


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _combine_signal_candidates(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        return {
            "heart_rate_bpm": None,
            "confidence": 0.0,
            "support": 0.0,
            "spread_bpm": None,
            "candidate_count": 0,
            "top_candidates": [],
        }

    enriched: list[dict[str, Any]] = []
    for candidate in candidates:
        hr = float(candidate["heart_rate_bpm"])
        weight = max(float(candidate.get("weighted_quality") or 0.0), 0.01)
        enriched.append({**candidate, "heart_rate_bpm": hr, "weighted_quality": weight})

    top_candidates = sorted(
        enriched,
        key=lambda item: item["weighted_quality"],
        reverse=True,
    )[:6]
    top_hrs = np.array([item["heart_rate_bpm"] for item in top_candidates], dtype=np.float32)
    top_weights = np.array(
        [item["weighted_quality"] for item in top_candidates],
        dtype=np.float32,
    )
    sorted_indices = np.argsort(top_hrs)
    sorted_hrs = top_hrs[sorted_indices]
    sorted_weights = top_weights[sorted_indices]
    median_index = int(
        np.searchsorted(np.cumsum(sorted_weights), sorted_weights.sum() / 2.0)
    )
    median_index = min(median_index, len(sorted_hrs) - 1)
    weighted_median = float(sorted_hrs[median_index])
    cluster_mask = np.abs(top_hrs - weighted_median) <= 12.0
    if not np.any(cluster_mask):
        cluster_mask = np.ones_like(top_hrs, dtype=bool)

    cluster_hrs = top_hrs[cluster_mask]
    cluster_weights = top_weights[cluster_mask]
    signal_hr = float(np.average(cluster_hrs, weights=cluster_weights))
    spread_bpm = float(
        np.sqrt(np.average((cluster_hrs - signal_hr) ** 2, weights=cluster_weights))
    )
    cluster_support = float(cluster_weights.sum() / max(top_weights.sum(), 1e-6))
    top_quality = float(top_weights.max()) if top_weights.size else 0.0
    dispersion_score = _clip01(1.0 - spread_bpm / 18.0)
    confidence = _clip01(
        0.50 * _clip01((top_quality - 0.22) / 0.48)
        + 0.30 * cluster_support
        + 0.20 * dispersion_score
    )

    return {
        "heart_rate_bpm": round(signal_hr, 1),
        "confidence": round(confidence, 3),
        "support": round(cluster_support, 3),
        "spread_bpm": round(spread_bpm, 2),
        "candidate_count": len(enriched),
        "top_candidates": [
            {
                "region": item["region"],
                "method": item["method"],
                "heart_rate_bpm": round(float(item["heart_rate_bpm"]), 1),
                "weighted_quality": round(float(item["weighted_quality"]), 3),
            }
            for item in top_candidates
        ],
    }


def summarise_roi_analysis(
    roi_analysis: RoiAnalysis,
    fps: float,
    stride: int = 1,
) -> dict[str, Any]:
    effective_fps = fps / max(stride, 1)
    regions: dict[str, Any] = {}
    region_quality: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []

    for name, values in roi_analysis.signals.items():
        array = np.asarray(values, dtype=np.float32)
        regions[name] = {
            "samples": int(array.size),
            "mean_green": round(float(array.mean()), 3) if array.size else None,
            "stdev_green": round(float(array.std()), 3) if array.size else None,
        }
        rgb_values = roi_analysis.rgb_signals.get(name, [])
        if rgb_values:
            best_region, region_candidates = _region_method_candidates(
                rgb_values,
                fps=effective_fps,
                region_name=name,
            )
            region_quality[name] = best_region
            candidates.extend(region_candidates)

    if region_quality:
        primary_region, quality_details = max(
            region_quality.items(),
            key=lambda item: item[1]["weighted_quality"],
        )
    else:
        primary_region = "forehead"
        quality_details = assess_pulse_quality(
            roi_analysis.signals.get(primary_region, []),
            fps=effective_fps,
        )
        quality_details["method"] = "green"
        quality_details["weighted_quality"] = quality_details["quality"]

    signal_cluster = _combine_signal_candidates(candidates)
    signal_coverage = (
        max((len(values) for values in roi_analysis.signals.values()), default=0)
        / max(roi_analysis.sampled_frames, 1)
    )
    signal_quality = _clip01(
        0.65 * signal_cluster["confidence"]
        + 0.20 * _clip01((signal_coverage - 0.55) / 0.35)
        + 0.15 * _clip01((quality_details.get("weighted_quality", 0.0) - 0.20) / 0.45)
    )
    respiratory = estimate_respiratory_rate(
        roi_analysis.rgb_signals,
        fps=effective_fps,
        primary_region=primary_region,
        primary_method=quality_details.get("method"),
    )

    return {
        "backend": roi_analysis.backend,
        "detections": roi_analysis.detections,
        "tracked_frames": roi_analysis.tracked_frames,
        "sampled_frames": roi_analysis.sampled_frames,
        "stride": stride,
        "effective_fps": round(float(effective_fps), 2),
        "error": roi_analysis.error,
        "signal_source": f"{primary_region}:{quality_details.get('method', 'green')}",
        "signal_coverage": round(float(signal_coverage), 3),
        "signal_quality": round(float(signal_quality), 3),
        "quality_details": quality_details,
        "region_quality": region_quality,
        "signal_cluster": signal_cluster,
        "respiratory": respiratory,
        "fallback_heart_rate_bpm": signal_cluster["heart_rate_bpm"]
        or quality_details["heart_rate_bpm"],
        "fallback_hrv_ms": quality_details["hrv_ms"],
        "regions": regions,
    }
