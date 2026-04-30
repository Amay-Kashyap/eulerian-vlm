import { startTransition, useEffect, useRef, useState } from "react";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/$/, "");
const MIME_CANDIDATES = [
  "video/webm;codecs=vp8",
  "video/webm;codecs=vp9",
  "video/webm",
];

function pickMimeType() {
  if (!window.MediaRecorder) {
    return "";
  }
  return (
    MIME_CANDIDATES.find((candidate) =>
      MediaRecorder.isTypeSupported(candidate),
    ) ?? ""
  );
}

export default function WebcamCapture({
  onBusyChange,
  onError,
  patientContext,
  onResult,
  onStatusChange,
  onStream,
}) {
  const chunksRef = useRef([]);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const stopTimeoutRef = useRef(null);
  const [recording, setRecording] = useState(false);

  useEffect(() => {
    void ensureCamera();
    return () => {
      if (stopTimeoutRef.current) {
        window.clearTimeout(stopTimeoutRef.current);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  async function ensureCamera() {
    if (streamRef.current) {
      return streamRef.current;
    }

    onStatusChange("Requesting webcam access...");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, frameRate: 30 },
      audio: false,
    });
    streamRef.current = stream;
    onStream(stream);
    onStatusChange(
      "Camera ready. Hold still in even lighting, then record a 10 second clip.",
    );
    return stream;
  }

  async function upload(blob) {
    onBusyChange(true);
    onStatusChange("Uploading clip to the FastAPI backend...");

    const formData = new FormData();
    formData.append("video", blob, "clip.webm");
    formData.append("feature_profile", "pulse_vitals_perfusion");

    if (patientContext?.age) {
      formData.append("patient_age", patientContext.age);
    }
    if (patientContext?.gender) {
      formData.append("patient_gender", patientContext.gender);
    }
    if (patientContext?.medicalHistory) {
      formData.append("medical_history", patientContext.medicalHistory);
    }

    const contextualDetails = {};
    if (patientContext?.symptoms) {
      contextualDetails.symptoms = patientContext.symptoms;
    }
    if (patientContext?.notes) {
      contextualDetails.notes = patientContext.notes;
    }
    if (Object.keys(contextualDetails).length > 0) {
      formData.append("patient_context_json", JSON.stringify(contextualDetails));
    }

    const response = await fetch(`${API_BASE_URL}/analyse`, {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail ?? "Backend analysis failed.");
    }

    startTransition(() => {
      onResult(payload);
    });

    onStatusChange(
      payload.error
        ? "Analysis completed with a model error fallback."
        : "Analysis complete. Review the amplified preview and dashboard.",
    );
  }

  async function handleRecord() {
    try {
      onError("");
      const stream = await ensureCamera();
      const mimeType = pickMimeType();
      chunksRef.current = [];

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onerror = () => {
        onError("Recording failed before the clip could be uploaded.");
      };

      recorder.onstop = async () => {
        try {
          const clip = new Blob(chunksRef.current, {
            type: mimeType || "video/webm",
          });
          await upload(clip);
        } catch (error) {
          onError(error.message);
          onStatusChange("Capture finished, but backend processing failed.");
        } finally {
          onBusyChange(false);
        }
      };

      recorder.start();
      setRecording(true);
      onStatusChange("Recording 10 seconds of webcam footage...");

      stopTimeoutRef.current = window.setTimeout(() => {
        recorder.stop();
        setRecording(false);
      }, 10000);
    } catch (error) {
      onBusyChange(false);
      onError(error.message);
      onStatusChange("Camera setup failed. Check browser permissions.");
    }
  }

  return (
    <section className="glass-panel space-y-4">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="eyebrow">Capture</p>
          <h2 className="mt-2 text-2xl font-semibold text-ink">
            Record a fresh 10 second window
          </h2>
        </div>
        <p className="max-w-sm text-sm leading-6 text-slate-600">
          The backend expects one browser clip, amplifies color motion, samples
          six frames, and sends them to OpenAI in a single request with the
          intake details you provided.
        </p>
      </div>

      <button
        className="control-button"
        disabled={recording}
        onClick={() => void handleRecord()}
        type="button"
      >
        {recording ? "Recording 10s..." : "Analyse"}
      </button>
    </section>
  );
}
