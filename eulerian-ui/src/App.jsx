import { useDeferredValue, useMemo, useState } from "react";
import Dashboard from "./components/Dashboard";
import DualPanel from "./components/DualPanel";
import PatientIntake from "./components/PatientIntake";
import WebcamCapture from "./components/WebcamCapture";

const PATIENT_CONTEXT_STORAGE_KEY = "eulerian-vlm-patient-context";

function readStoredPatientContext() {
  if (typeof window === "undefined") {
    return {
      age: "",
      gender: "",
      symptoms: "",
      medicalHistory: "",
      notes: "",
    };
  }

  try {
    const raw = window.localStorage.getItem(PATIENT_CONTEXT_STORAGE_KEY);
    if (!raw) {
      return {
        age: "",
        gender: "",
        symptoms: "",
        medicalHistory: "",
        notes: "",
      };
    }
    const parsed = JSON.parse(raw);
    return {
      age: parsed.age ?? "",
      gender: parsed.gender ?? "",
      symptoms: parsed.symptoms ?? "",
      medicalHistory: parsed.medicalHistory ?? "",
      notes: parsed.notes ?? "",
    };
  } catch {
    return {
      age: "",
      gender: "",
      symptoms: "",
      medicalHistory: "",
      notes: "",
    };
  }
}

const MOCK_RESULT = {
  heart_rate_bpm: 72,
  hrv_ms: 48.3,
  respiratory_rate_brpm: 16.2,
  capillary_refill_uniformity: 8.1,
  regional_blanching_detected: false,
  pulse_strength_score: 74,
  pulse_strength_state: "moderate",
  stability_score: 86,
  stability_state: "stable",
  perfusion_strength_score: 76,
  perfusion_strength_state: "strong",
  rhythm_regularity_score: 82,
  rhythm_state: "regular",
  arrhythmia_score: 18,
  arrhythmia_flag: false,
  arrhythmia_state: "clear",
  arrhythmia_source: "signal_rhythm_heuristic",
  sepsis_risk_score: 12,
  sepsis_risk_state: "low",
  sepsis_risk_source: "vitals_perfusion_heuristic",
  sepsis_summary: "Perfusion and vital signs look relatively reassuring in this clip.",
  confidence: 0.87,
  perfusion_state: "stable",
  directional_perfusion_state: "balanced",
  perfusion_stress_score: 18,
  perfusion_summary: "Peripheral circulation looks relatively stable.",
  feature_profile: "pulse_vitals_perfusion",
  hrv_source: "signal_proxy",
  respiratory_source: "midface:rgb_respiration",
  model: "gpt-5.4",
  clinical_notes:
    "Pulse-led HR with strong perfusion, rhythm appears regular, steady breathing, and sepsis screen is low.",
  sampled_indices: [0, 30, 60, 90, 120, 149],
  amplification: {
    low_freq_hz: 0.4,
    high_freq_hz: 4.0,
    alpha: 100,
    pyramid_levels: 4,
  },
  roi_summary: {
    fallback_heart_rate_bpm: 71.4,
    respiratory: {
      respiratory_rate_brpm: 16.2,
      respiratory_quality: 0.78,
    },
    regions: {
      forehead: { mean_green: 118.2, stdev_green: 3.4, samples: 150 },
      left_cheek: { mean_green: 110.6, stdev_green: 4.7, samples: 150 },
      perioral: { mean_green: 105.3, stdev_green: 5.2, samples: 150 },
    },
  },
  patient_context: {
    age: "54",
    gender: "female",
    symptoms: "fatigue, fever",
    medical_history: "type 2 diabetes",
    notes: "recently discharged after a urinary infection",
  },
};

export default function App() {
  const [stream, setStream] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState(
    "Open the camera, record a 10 second clip, and let the backend magnify the pulse.",
  );
  const [error, setError] = useState("");
  const [patientContext, setPatientContext] = useState(() =>
    readStoredPatientContext(),
  );
  const [intakeOpen, setIntakeOpen] = useState(true);

  const deferredResult = useDeferredValue(result);
  const displayResult = deferredResult ?? MOCK_RESULT;
  const patientSummary = useMemo(() => {
    const summary = [
      patientContext.age ? `Age ${patientContext.age}` : null,
      patientContext.gender
        ? String(patientContext.gender)
            .replace(/_/g, " ")
            .replace(/\b\w/g, (match) => match.toUpperCase())
        : null,
      patientContext.symptoms ? `Symptoms: ${patientContext.symptoms}` : null,
    ].filter(Boolean);
    return summary.join(" · ");
  }, [patientContext]);

  function persistPatientContext(nextContext) {
    setPatientContext(nextContext);
    if (typeof window !== "undefined") {
      window.localStorage.setItem(
        PATIENT_CONTEXT_STORAGE_KEY,
        JSON.stringify(nextContext),
      );
    }
  }

  function handleIntakeSubmit(nextContext) {
    persistPatientContext(nextContext);
    setIntakeOpen(false);
    setStatus(
      "Patient intake saved. Hold still in even lighting, then record a 10 second clip.",
    );
  }

  function handleIntakeSkip() {
    setIntakeOpen(false);
    setStatus(
      "Camera ready. You can still open patient intake later if you want a more contextualized reading.",
    );
  }

  return (
    <main className="min-h-screen px-4 py-6 sm:px-6 lg:px-10">
      <PatientIntake
        initialValue={patientContext}
        onSkip={handleIntakeSkip}
        onSubmit={handleIntakeSubmit}
        open={intakeOpen}
      />
      <div className="mx-auto flex max-w-7xl flex-col gap-6">
        <section className="glass-panel overflow-hidden">
          <div className="grid gap-6 lg:grid-cols-[1.25fr_0.75fr]">
            <div className="space-y-4">
              <p className="eyebrow">Project 1</p>
              <h1 className="font-display text-4xl text-ink sm:text-5xl">
                Eulerian VLM
              </h1>
              <p className="max-w-2xl text-sm leading-7 text-slate-700 sm:text-base">
                Webcam hemodynamic monitoring with Eulerian color amplification,
                OpenAI GPT-5.4, and a live clinical dashboard.
              </p>
              <div className="flex flex-wrap gap-3 text-xs uppercase tracking-[0.22em] text-slate-500">
                <span className="rounded-full border border-slate-300/70 px-3 py-1">
                  FastAPI
                </span>
                <span className="rounded-full border border-slate-300/70 px-3 py-1">
                  MediaPipe ROI
                </span>
                <span className="rounded-full border border-slate-300/70 px-3 py-1">
                  OpenAI Responses
                </span>
              </div>
            </div>

            <div className="status-card">
              <div>
                <p className="eyebrow">Live Status</p>
                <p className="mt-3 text-lg font-semibold text-ink">
                  {busy ? "Analyzing clip..." : "Ready for capture"}
                </p>
              </div>
              <p className="text-sm leading-6 text-slate-700">{status}</p>
              {error ? (
                <p className="rounded-2xl bg-red-50 px-4 py-3 text-sm text-red-700">
                  {error}
                </p>
              ) : null}
              <div className="rounded-[22px] border border-white/75 bg-white/70 p-4">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-[0.18em] text-slate-500">
                      Patient Context
                    </p>
                    <p className="mt-2 text-sm leading-6 text-slate-700">
                      {patientSummary || "No intake details added yet."}
                    </p>
                  </div>
                  <button
                    className="rounded-full border border-slate-300 px-4 py-2 text-xs font-semibold uppercase tracking-[0.16em] text-slate-700 transition hover:border-slate-400 hover:bg-slate-50"
                    onClick={() => setIntakeOpen(true)}
                    type="button"
                  >
                    Edit intake
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="grid gap-6 xl:grid-cols-[1.15fr_0.85fr]">
          <div className="space-y-6">
            <DualPanel
              stream={stream}
              previewVideo={deferredResult?.amplified_preview_video}
              previewFrames={deferredResult?.amplified_preview_frames}
              busy={busy}
            />
            <WebcamCapture
              onBusyChange={setBusy}
              onError={setError}
              patientContext={patientContext}
              onResult={setResult}
              onStatusChange={setStatus}
              onStream={setStream}
            />
          </div>

          <Dashboard
            busy={busy}
            isMock={!deferredResult}
            result={displayResult}
          />
        </section>
      </div>
    </main>
  );
}
