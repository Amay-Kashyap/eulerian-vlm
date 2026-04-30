# Gmail-Safe Share

If Gmail blocks the normal zip attachment, use the Gmail-safe archive instead:

```text
shareable-package\Eulerian-VLM-gmail-safe.zip
```

That archive renames blocked file types such as `.ps1` and `.js` so Gmail will allow the attachment.

## Recipient Steps

1. Unzip the folder.
2. From the unzipped project root, run:

```powershell
python .\restore_gmail_safe_files.py
```

3. Open the root `.env`.
4. Replace:

```env
OPENAI_API_KEY=PASTE_OPENAI_API_KEY_HERE
```

5. Start the app:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-local.ps1 -Bootstrap
```

On macOS or Linux:

```bash
bash ./start-local.sh --bootstrap
```

Then open:

```text
http://localhost:5173
```
