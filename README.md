# Eulerian VLM

Merged implementation of the original video/EVM plan, now adapted to use the
OpenAI API instead of Anthropic for multimodal inference.

- `eulerian_vlm_plan.docx`: video upload -> Eulerian color magnification -> ROI summaries -> frontend
- `vlm_claude_patch.docx`: originally described the VLM swap point; the runtime
  implementation now uses OpenAI Responses API with GPT-5.4 instead

## Backend

From the project root:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The backend now auto-loads environment variables from a root `.env` file.
See [LOCAL_RUN.md](./LOCAL_RUN.md) for a copy-paste local setup.
You can also launch both frontend and backend together with
[`start-local.ps1`](./start-local.ps1).

### Backend endpoints

- `GET /health`
- `POST /analyse`
- `POST /analyze`

`POST /analyse` expects one video file in the `video` form field. The backend:

1. Decodes the uploaded clip with OpenCV.
2. Runs a lightweight Eulerian color magnification pass in [evm.py](./evm.py).
3. Samples 6 evenly spaced amplified frames.
4. Sends those frames to OpenAI via [vlm.py](./vlm.py).
5. Returns the clinical JSON plus an amplified preview clip and ROI summaries.

## Frontend

From `eulerian-ui`:

```powershell
npm.cmd install
npm.cmd run dev
```

If the backend is not running on `http://localhost:8000`, set `VITE_API_BASE_URL` before starting Vite.

## Deploy: Vercel + Render

### 1. Deploy the backend to Render

This repo now includes [render.yaml](./render.yaml) for a Render Blueprint-backed web service.

In Render:

1. Create a new Blueprint and connect this repository.
2. Render will read `render.yaml` and create `eulerian-vlm-backend`.
3. Set `OPENAI_API_KEY` in the Render dashboard.
4. Set `CORS_ORIGINS` to your Vercel frontend URL after the frontend is deployed.

The backend uses the same commands Render documents for FastAPI:

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

After deploy, note the backend URL, for example:

```text
https://eulerian-vlm-backend.onrender.com
```

### 2. Deploy the frontend to Vercel

This repo keeps the frontend in `eulerian-ui`, so create a Vercel project with:

- Root Directory: `eulerian-ui`
- Framework Preset: `Vite`

Before the first production deploy, add this environment variable in Vercel:

```text
VITE_API_BASE_URL=https://your-render-service.onrender.com
```

`eulerian-ui/vercel.json` is included so SPA rewrites resolve to `index.html`.

### 3. Finish the cross-origin wiring

Once Vercel gives you the frontend URL, set Render's `CORS_ORIGINS` to that exact origin, for example:

```text
https://eulerian-vlm.vercel.app
```

If you use a preview deployment and want multiple origins, separate them with commas.

## Notes

- Browser recording uses `video/webm` via `MediaRecorder`.
- The backend falls back to JPEG preview frames if MP4 preview encoding is unavailable.
- OpenAI still requires a valid `OPENAI_API_KEY`; no model weights are hosted locally.
- ROI summaries are best-effort. If MediaPipe cannot initialize on a locked-down
  Windows machine, the backend still runs and returns `roi_summary.error`.
