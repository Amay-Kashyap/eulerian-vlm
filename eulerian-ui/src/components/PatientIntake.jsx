import { useEffect, useState } from "react";

const GENDER_OPTIONS = [
  { value: "", label: "Select" },
  { value: "female", label: "Female" },
  { value: "male", label: "Male" },
  { value: "non_binary", label: "Non-binary" },
  { value: "prefer_not_to_say", label: "Prefer not to say" },
];

const EMPTY_CONTEXT = {
  age: "",
  gender: "",
  symptoms: "",
  medicalHistory: "",
  notes: "",
};

function mergeContext(initialValue) {
  return {
    ...EMPTY_CONTEXT,
    ...(initialValue ?? {}),
  };
}

export default function PatientIntake({
  initialValue,
  open,
  onSkip,
  onSubmit,
}) {
  const [form, setForm] = useState(() => mergeContext(initialValue));

  useEffect(() => {
    if (open) {
      setForm(mergeContext(initialValue));
    }
  }, [initialValue, open]);

  if (!open) {
    return null;
  }

  function updateField(field, value) {
    setForm((current) => ({
      ...current,
      [field]: value,
    }));
  }

  function handleSubmit(event) {
    event.preventDefault();
    onSubmit({
      age: form.age.trim(),
      gender: form.gender.trim(),
      symptoms: form.symptoms.trim(),
      medicalHistory: form.medicalHistory.trim(),
      notes: form.notes.trim(),
    });
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/35 px-4 py-6 backdrop-blur-sm">
      <form
        className="glass-panel w-full max-w-3xl space-y-5 border border-white/80 bg-white/90 shadow-2xl"
        onSubmit={handleSubmit}
      >
        <div className="space-y-2">
          <p className="eyebrow">Patient Intake</p>
          <h2 className="font-display text-3xl text-ink">
            Tell us a little about the person being screened
          </h2>
          <p className="max-w-2xl text-sm leading-6 text-slate-600">
            These details help the VLM frame the screening result more
            appropriately. Everything here is optional, and you can edit it again
            later.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <label className="space-y-2">
            <span className="text-sm font-medium text-slate-700">Age</span>
            <input
              className="w-full rounded-[18px] border border-slate-200 bg-white px-4 py-3 text-sm text-ink outline-none transition focus:border-slate-400 focus:ring-2 focus:ring-slate-200"
              inputMode="numeric"
              max="120"
              min="0"
              onChange={(event) => updateField("age", event.target.value)}
              placeholder="e.g. 54"
              type="number"
              value={form.age}
            />
          </label>

          <label className="space-y-2">
            <span className="text-sm font-medium text-slate-700">Gender</span>
            <select
              className="w-full rounded-[18px] border border-slate-200 bg-white px-4 py-3 text-sm text-ink outline-none transition focus:border-slate-400 focus:ring-2 focus:ring-slate-200"
              onChange={(event) => updateField("gender", event.target.value)}
              value={form.gender}
            >
              {GENDER_OPTIONS.map((option) => (
                <option key={option.value || "empty"} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <label className="block space-y-2">
          <span className="text-sm font-medium text-slate-700">
            Current symptoms or concerns
          </span>
          <textarea
            className="min-h-[110px] w-full rounded-[18px] border border-slate-200 bg-white px-4 py-3 text-sm leading-6 text-ink outline-none transition focus:border-slate-400 focus:ring-2 focus:ring-slate-200"
            onChange={(event) => updateField("symptoms", event.target.value)}
            placeholder="e.g. fever, chills, fatigue, shortness of breath, dizziness"
            value={form.symptoms}
          />
        </label>

        <div className="grid gap-4 lg:grid-cols-2">
          <label className="block space-y-2">
            <span className="text-sm font-medium text-slate-700">
              Known conditions or medical history
            </span>
            <textarea
              className="min-h-[110px] w-full rounded-[18px] border border-slate-200 bg-white px-4 py-3 text-sm leading-6 text-ink outline-none transition focus:border-slate-400 focus:ring-2 focus:ring-slate-200"
              onChange={(event) => updateField("medicalHistory", event.target.value)}
              placeholder="e.g. diabetes, hypertension, recent infection, cardiac history"
              value={form.medicalHistory}
            />
          </label>

          <label className="block space-y-2">
            <span className="text-sm font-medium text-slate-700">
              Extra notes
            </span>
            <textarea
              className="min-h-[110px] w-full rounded-[18px] border border-slate-200 bg-white px-4 py-3 text-sm leading-6 text-ink outline-none transition focus:border-slate-400 focus:ring-2 focus:ring-slate-200"
              onChange={(event) => updateField("notes", event.target.value)}
              placeholder="e.g. post-op recovery, feeling unusually cold, clinician concern"
              value={form.notes}
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200/80 pt-4">
          <p className="text-xs uppercase tracking-[0.18em] text-slate-500">
            Screening support only, not a diagnosis
          </p>
          <div className="flex flex-wrap gap-3">
            <button
              className="rounded-[18px] border border-slate-300 px-4 py-3 text-sm font-medium text-slate-700 transition hover:border-slate-400 hover:bg-slate-50"
              onClick={onSkip}
              type="button"
            >
              Skip for now
            </button>
            <button className="control-button px-5 py-3 text-base" type="submit">
              Continue to app
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
