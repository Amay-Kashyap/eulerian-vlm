import { useEffect, useState } from "react";

const MALAYSIA_MERS_URL =
  "https://www.malaysia.gov.my/my/my-initiative/cyber-security-and-disaster-response-and-recovery/tindak-balas-serta-pemulihan-bencana/malaysia-emergency-response-services-mers-999";
const FEEDBACK_STORAGE_KEY = "eulerian-vlm-feedback";
const FEEDBACK_OPTIONS = [
  { value: "clear", label: "Clear" },
  { value: "helpful", label: "Helpful" },
  { value: "needs_work", label: "Needs work" },
  { value: "concerning", label: "Concerning" },
];

function formatMetric(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

function formatDirection(value) {
  switch (value) {
    case "centralized":
      return "Centralized";
    case "left_weaker":
      return "Left Weaker";
    case "right_weaker":
      return "Right Weaker";
    case "balanced":
      return "Balanced";
    default:
      return "--";
  }
}

function formatLabel(value) {
  if (!value) {
    return "--";
  }
  return String(value)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (match) => match.toUpperCase());
}

function StatCard({ label, value, suffix, tone = "default", meta }) {
  return (
    <article className={`metric-card metric-card-${tone}`}>
      <p className="text-xs uppercase tracking-[0.22em] text-slate-500">{label}</p>
      <div className="mt-4 flex items-end gap-2">
        <span className="text-3xl font-semibold text-ink">{value}</span>
        {suffix ? <span className="pb-1 text-sm text-slate-500">{suffix}</span> : null}
      </div>
      {meta ? <p className="mt-3 text-xs leading-5 text-slate-500">{meta}</p> : null}
    </article>
  );
}

function isWorrisomeResult(result, riskScore, arrhythmiaScore, perfusionStress) {
  const sepsisState = String(result.sepsis_risk_state ?? "").toLowerCase();
  const arrhythmiaState = String(result.arrhythmia_state ?? "").toLowerCase();

  return (
    riskScore >= 35 ||
    arrhythmiaScore >= 35 ||
    perfusionStress >= 45 ||
    Boolean(result.arrhythmia_flag) ||
    sepsisState === "watch" ||
    sepsisState === "high" ||
    arrhythmiaState === "watch" ||
    arrhythmiaState === "flagged"
  );
}

function summarizePatientContext(patientContext) {
  const pieces = [
    patientContext.age ? `Age ${patientContext.age}` : null,
    patientContext.gender ? formatLabel(patientContext.gender) : null,
    patientContext.symptoms ? `Symptoms: ${patientContext.symptoms}` : null,
  ].filter(Boolean);

  return pieces.length > 0 ? pieces.join(" | ") : "No patient context supplied";
}

export default function Dashboard({ busy, isMock, result }) {
  const [feedbackRating, setFeedbackRating] = useState("");
  const [feedbackNotes, setFeedbackNotes] = useState("");
  const [feedbackStatus, setFeedbackStatus] = useState("");

  const riskScore = Math.max(0, Math.min(100, Number(result.sepsis_risk_score ?? 0)));
  const arrhythmiaScore = Math.max(
    0,
    Math.min(100, Number(result.arrhythmia_score ?? 0)),
  );
  const rhythmScore = Math.max(
    0,
    Math.min(100, Number(result.rhythm_regularity_score ?? 0)),
  );
  const confidence = Math.max(0, Math.min(1, Number(result.confidence ?? 0)));
  const confidencePercent = Math.round(confidence * 100);
  const respiratoryRate = result.respiratory_rate_brpm;
  const perfusionStress = Math.max(
    0,
    Math.min(100, Number(result.perfusion_stress_score ?? 0)),
  );
  const perfusionStrength = Math.max(
    0,
    Math.min(100, Number(result.perfusion_strength_score ?? 0)),
  );
  const pulseStrength = Math.max(
    0,
    Math.min(100, Number(result.pulse_strength_score ?? 0)),
  );
  const stability = Math.max(0, Math.min(100, Number(result.stability_score ?? 0)));
  const patientContext = result.patient_context ?? {};
  const worrisome = isWorrisomeResult(
    result,
    riskScore,
    arrhythmiaScore,
    perfusionStress,
  );
  const meterStyle = {
    background: `conic-gradient(#d95b43 ${riskScore * 3.6}deg, rgba(61, 124, 115, 0.12) 0deg)`,
  };

  useEffect(() => {
    setFeedbackStatus("");
  }, [result]);

  function handleSaveFeedback() {
    const trimmedNotes = feedbackNotes.trim();
    if (!feedbackRating && !trimmedNotes) {
      setFeedbackStatus("Add a quick rating or note before saving feedback.");
      return;
    }

    try {
      const raw = window.localStorage.getItem(FEEDBACK_STORAGE_KEY);
      const existing = raw ? JSON.parse(raw) : [];
      const nextEntry = {
        timestamp: new Date().toISOString(),
        rating: feedbackRating || null,
        notes: trimmedNotes || null,
        sepsis_risk_score: riskScore,
        arrhythmia_score: arrhythmiaScore,
        confidence: confidence,
        feature_profile: result.feature_profile ?? null,
      };
      const nextLog = [nextEntry, ...(Array.isArray(existing) ? existing : [])].slice(
        0,
        20,
      );
      window.localStorage.setItem(
        FEEDBACK_STORAGE_KEY,
        JSON.stringify(nextLog),
      );
      setFeedbackStatus("Feedback saved on this device.");
      setFeedbackNotes("");
    } catch {
      setFeedbackStatus("Feedback could not be saved in this browser.");
    }
  }

  return (
    <section className="glass-panel space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="eyebrow">Clinical Dashboard</p>
          <h2 className="mt-2 text-2xl font-semibold text-ink">
            Structured model output
          </h2>
        </div>
        <div className="flex items-center gap-2">
          {isMock ? (
            <span className="rounded-full bg-amber-100 px-3 py-1 text-xs font-medium uppercase tracking-[0.18em] text-amber-700">
              Mock view
            </span>
          ) : null}
          {result.error ? (
            <span className="rounded-full bg-red-100 px-3 py-1 text-xs font-medium uppercase tracking-[0.18em] text-red-700">
              Fallback
            </span>
          ) : null}
        </div>
      </div>

      <div className="rounded-[24px] border border-slate-200/80 bg-white/80 px-5 py-4 shadow-soft">
        <p className="text-xs uppercase tracking-[0.2em] text-slate-500">
          Patient Context
        </p>
        <p className="mt-2 text-sm leading-6 text-slate-700">
          {summarizePatientContext(patientContext)}
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Heart Rate"
          suffix="BPM"
          tone="pulse"
          value={formatMetric(result.heart_rate_bpm, 0)}
          meta={formatLabel(result.heart_rate_source)}
        />
        <StatCard
          label="HRV"
          suffix="ms"
          tone="calm"
          value={formatMetric(result.hrv_ms, 1)}
          meta={formatLabel(result.hrv_source)}
        />
        <StatCard
          label="Resp. Rate"
          suffix="br/min"
          tone="calm"
          value={formatMetric(respiratoryRate, 1)}
          meta={formatLabel(result.respiratory_source)}
        />
        <StatCard
          label="Pulse Strength"
          suffix="/ 100"
          tone="calm"
          value={formatMetric(pulseStrength, 0)}
          meta={formatLabel(result.pulse_strength_state)}
        />
        <StatCard
          label="Stability"
          suffix="/ 100"
          tone="calm"
          value={formatMetric(stability, 0)}
          meta={formatLabel(result.stability_state)}
        />
        <StatCard
          label="Rhythm Score"
          suffix="/ 100"
          tone="default"
          value={formatMetric(rhythmScore, 0)}
          meta={formatLabel(result.rhythm_state)}
        />
        <StatCard
          label="Confidence"
          suffix="%"
          value={formatMetric(confidencePercent, 0)}
          meta={`Signal quality ${formatMetric(result.confidence_breakdown?.signal_quality, 2)}`}
        />
        <StatCard
          label="Capillary Uniformity"
          suffix="/ 10"
          value={formatMetric(result.capillary_refill_uniformity, 1)}
          meta={
            result.regional_blanching_detected
              ? "Regional blanching detected"
              : "No regional blanching"
          }
        />
        <StatCard
          label="Perfusion Strength"
          suffix="/ 100"
          value={formatMetric(perfusionStrength, 0)}
          meta={`${formatLabel(result.perfusion_strength_state)} | Stress ${formatMetric(perfusionStress, 0)}`}
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-[0.85fr_1.15fr]">
        <article className="rounded-[28px] border border-slate-200/80 bg-white/80 p-5 shadow-soft">
          <p className="text-xs uppercase tracking-[0.22em] text-slate-500">
            Sepsis risk score
          </p>
          <div className="mt-5 flex items-center gap-5">
            <div className="risk-meter" style={meterStyle}>
              <div className="risk-meter-core">
                <span className="text-3xl font-semibold text-ink">{riskScore}</span>
                <span className="text-xs uppercase tracking-[0.2em] text-slate-500">
                  /100
                </span>
              </div>
            </div>
            <div className="space-y-3 text-sm leading-6 text-slate-600">
              <p>{busy ? "Awaiting new clip..." : result.clinical_notes}</p>
              <p>{result.sepsis_summary}</p>
              <p>{result.perfusion_summary}</p>
              <p>
                ROI fallback HR:{" "}
                <span className="font-semibold text-ink">
                  {formatMetric(result.roi_summary?.fallback_heart_rate_bpm, 1)}
                </span>
              </p>
            </div>
          </div>
        </article>

        <article className="rounded-[28px] border border-slate-200/80 bg-white/80 p-5 shadow-soft">
          <p className="text-xs uppercase tracking-[0.22em] text-slate-500">
            Perfusion and sampling
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <span className="flag-chip">
              Profile: {formatLabel(result.feature_profile)}
            </span>
            <span className="flag-chip">
              Perfusion: {formatLabel(result.perfusion_state)}
            </span>
            <span className="flag-chip">
              Direction: {formatDirection(result.directional_perfusion_state)}
            </span>
            <span className="flag-chip">
              Arrhythmia: {formatLabel(result.arrhythmia_state)}
            </span>
          </div>

          <dl className="mt-5 grid gap-3 text-sm text-slate-600 sm:grid-cols-2">
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">Model</dt>
              <dd className="mt-1 font-medium text-ink">{result.model ?? "gpt-5.4"}</dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Sampled frames
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {result.sampled_indices?.join(", ") ?? "0, 30, 60, 90, 120, 149"}
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                ROI tracked frames
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {result.roi_summary?.tracked_frames ??
                  result.roi_summary?.detections ??
                  "--"}
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">Clip FPS</dt>
              <dd className="mt-1 font-medium text-ink">{formatMetric(result.fps, 2)}</dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Resp. quality
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {formatMetric(
                  Math.round(Number(result.respiratory_quality ?? 0) * 100),
                  0,
                )}
                %
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Signal source
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {result.roi_summary?.signal_source ?? "--"}
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Sepsis source
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {formatLabel(result.sepsis_risk_source)}
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Arrhythmia source
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {formatLabel(result.arrhythmia_source)}
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">Age</dt>
              <dd className="mt-1 font-medium text-ink">
                {patientContext.age ?? "--"}
              </dd>
            </div>
            <div>
              <dt className="uppercase tracking-[0.18em] text-slate-500">Gender</dt>
              <dd className="mt-1 font-medium text-ink">
                {formatLabel(patientContext.gender)}
              </dd>
            </div>
            <div className="sm:col-span-2">
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Symptoms
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {patientContext.symptoms ?? "--"}
              </dd>
            </div>
            <div className="sm:col-span-2">
              <dt className="uppercase tracking-[0.18em] text-slate-500">
                Medical history
              </dt>
              <dd className="mt-1 font-medium text-ink">
                {patientContext.medical_history ?? "--"}
              </dd>
            </div>
            <div className="sm:col-span-2">
              <dt className="uppercase tracking-[0.18em] text-slate-500">Notes</dt>
              <dd className="mt-1 font-medium text-ink">
                {patientContext.notes ?? "--"}
              </dd>
            </div>
          </dl>

          {result.roi_summary?.error ? (
            <p className="mt-4 rounded-2xl bg-amber-50 px-4 py-3 text-sm leading-6 text-amber-800">
              ROI helpers are currently unavailable on this machine, so the app
              is running without MediaPipe-derived region summaries.
            </p>
          ) : null}
        </article>
      </div>

      <div className="grid gap-4 lg:grid-cols-[0.9fr_1.1fr]">
        <article className="rounded-[28px] border border-slate-200/80 bg-white/80 p-5 shadow-soft">
          <p className="text-xs uppercase tracking-[0.22em] text-slate-500">
            Recommended next step
          </p>
          {worrisome ? (
            <div className="mt-4 space-y-4">
              <div className="rounded-[24px] border border-red-200 bg-red-50 px-5 py-4">
                <p className="text-sm font-semibold uppercase tracking-[0.18em] text-red-700">
                  Worrisome screening pattern
                </p>
                <p className="mt-3 text-sm leading-6 text-red-900">
                  If the person looks acutely unwell, is confused, struggling to
                  breathe, has chest pain, or this result matches a real clinical
                  concern, call Malaysia Emergency Response Services at{" "}
                  <a className="font-semibold underline" href="tel:999">
                    999
                  </a>{" "}
                  and seek urgent in-person medical care.
                </p>
              </div>
              <div className="rounded-[24px] border border-slate-200 bg-slate-50 px-5 py-4 text-sm leading-6 text-slate-700">
                <p className="font-semibold text-ink">
                  Malaysia emergency line
                </p>
                <p className="mt-2">
                  MERS 999 is the official integrated emergency number covering
                  police, fire and rescue, health, maritime, and civil defense.
                </p>
                <a
                  className="mt-3 inline-flex rounded-full border border-slate-300 px-4 py-2 text-xs font-semibold uppercase tracking-[0.16em] text-slate-700 transition hover:border-slate-400 hover:bg-white"
                  href={MALAYSIA_MERS_URL}
                  rel="noreferrer"
                  target="_blank"
                >
                  Official Malaysia 999 info
                </a>
              </div>
            </div>
          ) : (
            <div className="mt-4 rounded-[24px] border border-emerald-200 bg-emerald-50 px-5 py-4 text-sm leading-6 text-emerald-900">
              <p className="font-semibold uppercase tracking-[0.18em] text-emerald-700">
                No emergency prompt from this screen
              </p>
              <p className="mt-3">
                This run does not trigger the Malaysia helpline card. If the
                person still looks unwell or symptoms are getting worse, do not
                rely on the app alone.
              </p>
            </div>
          )}
        </article>

        <article className="rounded-[28px] border border-slate-200/80 bg-white/80 p-5 shadow-soft">
          <p className="text-xs uppercase tracking-[0.22em] text-slate-500">
            Give feedback
          </p>
          <h3 className="mt-2 text-xl font-semibold text-ink">
            Tell us how this result felt
          </h3>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            Save a short impression after each run so we can see which screens
            felt clear, concerning, or still need tuning.
          </p>

          <div className="mt-4 flex flex-wrap gap-3">
            {FEEDBACK_OPTIONS.map((option) => {
              const selected = feedbackRating === option.value;
              return (
                <button
                  key={option.value}
                  className={`rounded-full px-4 py-2 text-xs font-semibold uppercase tracking-[0.16em] transition ${
                    selected
                      ? "border border-ink bg-ink text-white"
                      : "border border-slate-300 bg-white text-slate-700 hover:border-slate-400 hover:bg-slate-50"
                  }`}
                  onClick={() => setFeedbackRating(option.value)}
                  type="button"
                >
                  {option.label}
                </button>
              );
            })}
          </div>

          <label className="mt-4 block space-y-2">
            <span className="text-sm font-medium text-slate-700">
              Quick note
            </span>
            <textarea
              className="min-h-[140px] w-full rounded-[18px] border border-slate-200 bg-white px-4 py-3 text-sm leading-6 text-ink outline-none transition focus:border-slate-400 focus:ring-2 focus:ring-slate-200"
              onChange={(event) => setFeedbackNotes(event.target.value)}
              placeholder="What looked right, what felt off, and what would have helped you trust this result more?"
              value={feedbackNotes}
            />
          </label>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs uppercase tracking-[0.16em] text-slate-500">
              Saved locally in this browser
            </p>
            <button className="control-button px-5 py-3 text-base" onClick={handleSaveFeedback} type="button">
              Save feedback
            </button>
          </div>

          {feedbackStatus ? (
            <p className="mt-4 rounded-2xl bg-slate-50 px-4 py-3 text-sm text-slate-700">
              {feedbackStatus}
            </p>
          ) : null}
        </article>
      </div>
    </section>
  );
}
