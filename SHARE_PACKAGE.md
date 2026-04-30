# Shareable Package

This project can be handed to someone else as a single zip file.

If Gmail blocks the standard archive, use the Gmail-safe archive described in [GMAIL_SHARE.md](GMAIL_SHARE.md).

## Recipient Steps

1. Unzip the folder.
2. Open the root `.env`.
3. Replace:

```env
OPENAI_API_KEY=PASTE_OPENAI_API_KEY_HERE
```

4. From the project root, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-local.ps1 -Bootstrap
```

On macOS or Linux, run:

```bash
bash ./start-local.sh --bootstrap
```

That command will:

- create the Python virtual environment if needed
- install backend dependencies
- install frontend dependencies
- launch backend and frontend in separate PowerShell windows

Then open:

```text
http://localhost:5173
```

## Build The Shareable Zip

From the project root, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\build-shareable-package.ps1
```

The zip will be written to:

```text
shareable-package\Eulerian-VLM-shareable.zip
```

The same command also builds:

```text
shareable-package\Eulerian-VLM-gmail-safe.zip
```
