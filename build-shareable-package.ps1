param()

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$packageRoot = Join-Path $root "shareable-package"
$frontendSource = Join-Path $root "eulerian-ui"
$standardStagingDir = Join-Path $packageRoot "Eulerian-VLM"
$standardZipPath = Join-Path $packageRoot "Eulerian-VLM-shareable.zip"
$gmailStagingDir = Join-Path $packageRoot "Eulerian-VLM-gmail-safe"
$gmailZipPath = Join-Path $packageRoot "Eulerian-VLM-gmail-safe.zip"

$rootFiles = @(
    "main.py",
    "evm.py",
    "vlm.py",
    "validate_dataset.py",
    "requirements.txt",
    "README.md",
    "LOCAL_RUN.md",
    "SHARE_PACKAGE.md",
    "GMAIL_SHARE.md",
    "start-local.ps1",
    "start-local.sh",
    "build-shareable-package.ps1",
    "restore_gmail_safe_files.py",
    ".env.example",
    ".python-version",
    ".gitignore"
)

$frontendFiles = @(
    "package.json",
    "package-lock.json",
    "index.html",
    "vite.config.js",
    "tailwind.config.js",
    "postcss.config.js",
    "vercel.json",
    ".env.example",
    ".env.local.example"
)

function Reset-Directory {
    param([string]$Path)

    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Recurse -Force
    }
    New-Item -ItemType Directory -Path $Path | Out-Null
}

function Copy-IfExists {
    param(
        [string]$Source,
        [string]$Destination
    )

    if (Test-Path -LiteralPath $Source) {
        Copy-Item -LiteralPath $Source -Destination $Destination -Recurse -Force
    }
}

function Stage-Package {
    param([string]$StagingDir)

    $frontendTarget = Join-Path $StagingDir "eulerian-ui"

    Reset-Directory -Path $StagingDir
    New-Item -ItemType Directory -Path $frontendTarget | Out-Null

    foreach ($file in $rootFiles) {
        Copy-IfExists -Source (Join-Path $root $file) -Destination $StagingDir
    }

    foreach ($file in $frontendFiles) {
        Copy-IfExists -Source (Join-Path $frontendSource $file) -Destination $frontendTarget
    }

    Copy-IfExists -Source (Join-Path $frontendSource "src") -Destination $frontendTarget
    Copy-IfExists -Source (Join-Path $frontendSource "public") -Destination $frontendTarget

    Set-Content -LiteralPath (Join-Path $StagingDir ".env") -Value @"
OPENAI_API_KEY=PASTE_OPENAI_API_KEY_HERE
OPENAI_MODEL=gpt-5.4
VITE_API_BASE_URL=http://localhost:8000
CORS_ORIGINS=http://localhost:5173
"@

    Set-Content -LiteralPath (Join-Path $frontendTarget ".env.local") -Value @"
VITE_API_BASE_URL=http://localhost:8000
"@
}

function Rename-GmailBlockedExtensions {
    param([string]$StagingDir)

    $renameMap = @{
        ".ps1" = ".ps1.txt"
        ".sh" = ".sh.txt"
        ".js" = ".js.txt"
        ".mjs" = ".mjs.txt"
    }

    $files = Get-ChildItem -LiteralPath $StagingDir -Recurse -File |
        Sort-Object { $_.FullName.Length } -Descending

    foreach ($file in $files) {
        foreach ($suffix in $renameMap.Keys) {
            if ($file.Name.EndsWith($suffix)) {
                $newName = $file.Name.Substring(0, $file.Name.Length - $suffix.Length) + $renameMap[$suffix]
                Rename-Item -LiteralPath $file.FullName -NewName $newName
                break
            }
        }
    }
}

Reset-Directory -Path $packageRoot
Stage-Package -StagingDir $standardStagingDir
Compress-Archive -Path $standardStagingDir -DestinationPath $standardZipPath -Force

Stage-Package -StagingDir $gmailStagingDir
Rename-GmailBlockedExtensions -StagingDir $gmailStagingDir
Compress-Archive -Path $gmailStagingDir -DestinationPath $gmailZipPath -Force

Write-Host "Shareable packages created:" -ForegroundColor Green
Write-Host $standardZipPath -ForegroundColor Yellow
Write-Host $gmailZipPath -ForegroundColor Yellow
