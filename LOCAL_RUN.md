# Local Run

## 1. Create env files

Create a backend `.env` in the project root:

```env
OPENAI_API_KEY=your_real_openai_key
OPENAI_MODEL=gpt-5.4
VITE_API_BASE_URL=http://localhost:8000
CORS_ORIGINS=http://localhost:5173
```

Create a frontend `eulerian-ui/.env.local`:

```env
VITE_API_BASE_URL=http://localhost:8000
```

## 2. Start the backend

From the project root:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

`main.py` and `vlm.py` load the root `.env` automatically, so you do not need to set `OPENAI_API_KEY` in PowerShell each time.

## 3. Start the frontend

From `eulerian-ui`:

```powershell
npm.cmd install
npm.cmd run dev
```

## One command option

Windows from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-local.ps1
```

If you want the script to create `.venv` and install missing dependencies the first time:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-local.ps1 -Bootstrap
```

macOS or Linux from the project root:

```bash
bash ./start-local.sh
```

First run with bootstrap:

```bash
bash ./start-local.sh --bootstrap
```

## 4. Open the app

Open:

```text
http://localhost:5173
```

## Notes

- The backend runs locally.
- The 6 sampled frames are still sent to OpenAI's API, so internet access is required.
- If ROI helpers fail on your Windows machine, the main EVM + OpenAI flow still runs and the response will include `roi_summary.error`.
- The macOS/Linux launcher keeps the backend in the background and the frontend in the current terminal. Press `Ctrl+C` in the frontend terminal to stop both.
