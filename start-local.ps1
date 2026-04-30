param(
    [switch]$Bootstrap
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$frontendDir = Join-Path $root "eulerian-ui"
$backendPython = Join-Path $root ".venv\Scripts\python.exe"
$backendEnvFile = Join-Path $root ".env"
$frontendEnvFile = Join-Path $frontendDir ".env.local"
$backendPort = 8001
$frontendPort = 5176
$localHost = "127.0.0.1"

function Quote-Path {
    param([string]$Value)
    return "'" + $Value.Replace("'", "''") + "'"
}

if (-not (Test-Path -LiteralPath $backendEnvFile)) {
    throw "Missing backend env file: $backendEnvFile"
}

if (-not (Test-Path -LiteralPath $frontendEnvFile)) {
    throw "Missing frontend env file: $frontendEnvFile"
}

$openAiKeyLine = Get-Content -LiteralPath $backendEnvFile |
    Where-Object { $_ -match '^\s*OPENAI_API_KEY\s*=' } |
    Select-Object -First 1

if (-not $openAiKeyLine) {
    throw "Missing OPENAI_API_KEY in $backendEnvFile"
}

$openAiKey = ($openAiKeyLine -split '=', 2)[1].Trim()
if (
    -not $openAiKey -or
    $openAiKey -in @(
        "replace_me_with_your_openai_api_key",
        "PASTE_OPENAI_API_KEY_HERE",
        "your_real_openai_key",
        "sk-proj-..."
    )
) {
    throw "Edit $backendEnvFile and set OPENAI_API_KEY before starting the app."
}

if ($Bootstrap -and -not (Test-Path -LiteralPath $backendPython)) {
    Write-Host "Creating virtual environment and installing backend dependencies..." -ForegroundColor Cyan
    python -m venv (Join-Path $root ".venv")
    & $backendPython -m pip install -r (Join-Path $root "requirements.txt")
}

if (-not (Test-Path -LiteralPath $backendPython)) {
    throw "Missing backend virtualenv. Run with -Bootstrap once, or create .venv manually."
}

if ($Bootstrap -and -not (Test-Path -LiteralPath (Join-Path $frontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
    Push-Location $frontendDir
    try {
        npm.cmd install
    }
    finally {
        Pop-Location
    }
}

$backendCommand = @"
Set-Location -LiteralPath $(Quote-Path $root)
& $(Quote-Path $backendPython) -m uvicorn main:app --reload --host $localHost --port $backendPort
"@

$frontendCommand = @"
Set-Location -LiteralPath $(Quote-Path $frontendDir)
npm.cmd run dev -- --host $localHost --port $frontendPort --strictPort
"@

$backendProcess = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backendCommand `
    -PassThru

$frontendProcess = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontendCommand `
    -PassThru

Write-Host "Backend started in a new window (PID $($backendProcess.Id))." -ForegroundColor Green
Write-Host "Frontend started in a new window (PID $($frontendProcess.Id))." -ForegroundColor Green
Write-Host "Frontend URL: http://localhost:$frontendPort" -ForegroundColor Yellow
Write-Host "Backend URL:  http://localhost:$backendPort" -ForegroundColor Yellow
