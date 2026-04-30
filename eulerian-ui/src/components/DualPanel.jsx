import { useEffect, useRef, useState } from "react";

export default function DualPanel({ stream, previewVideo, previewFrames, busy }) {
  const liveVideoRef = useRef(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [videoSrc, setVideoSrc] = useState("");
  const [videoFailed, setVideoFailed] = useState(false);

  useEffect(() => {
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = stream ?? null;
    }
  }, [stream]);

  useEffect(() => {
    setVideoFailed(false);
  }, [previewVideo]);

  useEffect(() => {
    if (!previewVideo?.data) {
      setVideoSrc("");
      return undefined;
    }

    try {
      const mimeType = previewVideo.mime_type || "video/mp4";
      const binary = atob(previewVideo.data);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: mimeType });
      const objectUrl = URL.createObjectURL(blob);
      setVideoSrc(objectUrl);
      return () => URL.revokeObjectURL(objectUrl);
    } catch (_error) {
      setVideoFailed(true);
      setVideoSrc("");
      return undefined;
    }
  }, [previewVideo]);

  useEffect(() => {
    setFrameIndex(0);
    if ((previewVideo && !videoFailed) || !previewFrames?.length) {
      return undefined;
    }
    const intervalId = window.setInterval(() => {
      setFrameIndex((current) => (current + 1) % previewFrames.length);
    }, 120);
    return () => window.clearInterval(intervalId);
  }, [previewFrames, previewVideo, videoFailed]);

  const showVideo = Boolean(previewVideo && videoSrc && !videoFailed);
  const previewFrameSrc =
    (!previewVideo || videoFailed) && previewFrames?.length
      ? `data:image/jpeg;base64,${previewFrames[frameIndex]}`
      : "";

  return (
    <section className="glass-panel space-y-4">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="eyebrow">Signal View</p>
          <h2 className="mt-2 text-2xl font-semibold text-ink">
            Live input beside the amplified output
          </h2>
        </div>
        <p className="text-sm text-slate-600">
          Left panel stays live. Right panel shows the most recent EVM result.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <article className="panel-frame">
          <div className="panel-header">
            <span>Live webcam</span>
            <span>{busy ? "Recording / analyzing" : "Live"}</span>
          </div>
          <video
            ref={liveVideoRef}
            autoPlay
            muted
            playsInline
            className="video-surface"
          />
        </article>

        <article className="panel-frame">
          <div className="panel-header">
            <span>Amplified preview</span>
            <span>{showVideo || previewFrames?.length ? "Latest clip" : "Waiting"}</span>
          </div>

          {showVideo ? (
            <video
              autoPlay
              className="video-surface"
              controls
              loop
              muted
              onError={() => setVideoFailed(true)}
              playsInline
              src={videoSrc}
            />
          ) : previewFrameSrc ? (
            <div className="relative">
              <img
                alt="Amplified preview frames"
                className="video-surface object-cover"
                src={previewFrameSrc}
              />
              {videoFailed ? (
                <div className="absolute left-3 top-3 rounded-full bg-white/85 px-3 py-1 text-xs font-semibold uppercase tracking-[0.18em] text-slate-600">
                  Video fallback
                </div>
              ) : null}
            </div>
          ) : (
            <div className="placeholder-surface">
              <div className="placeholder-grid" />
              <p className="max-w-xs text-center text-sm leading-6 text-slate-600">
                Record a clip to populate the amplified panel. The backend will
                return a preview video when encoding succeeds, or a JPEG frame
                sequence as a fallback.
              </p>
            </div>
          )}
        </article>
      </div>
    </section>
  );
}
