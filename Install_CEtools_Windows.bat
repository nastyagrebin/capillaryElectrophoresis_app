@echo off
REM ============================================================================
REM CEtools One-Click Windows Installer
REM Send this single file to any Windows 10/11 user. Double-click it once to
REM install CEtools and add a clickable CEtools icon to the Desktop
REM (no Conda, Git, or Admin password required).
REM ============================================================================
setlocal
title CEtools - One-Click Windows Installer

set "TMP_PS1=%TEMP%\cetools_install_%RANDOM%.ps1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$lines = Get-Content -LiteralPath '%~f0'; $idx = [Array]::IndexOf($lines, '::===POWERSHELL==='); $lines[($idx+1)..($lines.Length-1)] | Set-Content -LiteralPath '%TMP_PS1%' -Encoding UTF8"
if errorlevel 1 (
    echo Failed to extract installer script.
    pause
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%TMP_PS1%"
set "RC=%ERRORLEVEL%"
del /f /q "%TMP_PS1%" >nul 2>&1

if not "%RC%"=="0" (
    echo.
    echo Installation encountered an error. See the messages above.
    pause
    exit /b %RC%
)
endlocal
exit /b 0
::===POWERSHELL===
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Add-Type -AssemblyName System.Windows.Forms

Write-Host "============================================================"
Write-Host "  CEtools - One-Click Windows Installer"
Write-Host "============================================================"
Write-Host ""
Write-Host "This will set up CEtools automatically and add a clickable"
Write-Host "CEtools icon to your Desktop. No admin password required."
Write-Host ""

$GitHubRepo = "nastyagrebin/capillaryElectrophoresis_app"
$Branch     = if ($env:CETOOLS_BRANCH) { $env:CETOOLS_BRANCH } else { "main" }
$AppSupport = Join-Path $env:LOCALAPPDATA "CEtools"
$RepoDir    = Join-Path $AppSupport "repo"
$VenvDir    = Join-Path $AppSupport ".venv"

New-Item -ItemType Directory -Force -Path $AppSupport | Out-Null

# ---- Step 1: Ensure uv is installed ----
Write-Host "[1/4] Checking Python manager (uv)..."
$uvBins = @(
    (Join-Path $env:USERPROFILE ".local\bin"),
    (Join-Path $env:USERPROFILE ".cargo\bin")
)
foreach ($b in $uvBins) {
    if ((Test-Path $b) -and ($env:PATH -notlike "*$b*")) {
        $env:PATH = "$b;$env:PATH"
    }
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "      Installing uv (standalone Python manager)..."
    Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
    foreach ($b in $uvBins) {
        if ((Test-Path $b) -and ($env:PATH -notlike "*$b*")) {
            $env:PATH = "$b;$env:PATH"
        }
    }
}
$uvExe = (Get-Command uv).Source
Write-Host "      Found uv: $uvExe"

# ---- Step 2: Download CEtools from GitHub ----
Write-Host ""
Write-Host "[2/4] Downloading CEtools ($Branch) from GitHub..."
$latestSha = ""
try {
    $headers = @{ "Accept" = "application/vnd.github+json"; "User-Agent" = "CEtools-Installer" }
    $resp = Invoke-RestMethod -Uri "https://api.github.com/repos/$GitHubRepo/commits/$Branch" -Headers $headers -TimeoutSec 10
    $latestSha = [string]$resp.sha
} catch {}

$tmpDir = Join-Path $env:TEMP ("cetools_install_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
try {
    $zipPath = Join-Path $tmpDir "src.zip"
    $zipUrl  = "https://github.com/$GitHubRepo/archive/refs/heads/$Branch.zip"
    Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force
    $extracted = Get-ChildItem -Path $tmpDir -Directory | Select-Object -First 1
    if (-not $extracted -or -not (Test-Path (Join-Path $extracted.FullName "app\app.py"))) {
        throw "Downloaded archive did not contain app\app.py."
    }
    $oldDir = "$RepoDir.old"
    if (Test-Path $oldDir) { Remove-Item $oldDir -Recurse -Force }
    if (Test-Path $RepoDir) { Move-Item $RepoDir $oldDir -Force }
    Move-Item $extracted.FullName $RepoDir -Force
    if (Test-Path $oldDir) { Remove-Item $oldDir -Recurse -Force -ErrorAction SilentlyContinue }
    if ($latestSha) {
        Set-Content -Path (Join-Path $RepoDir ".cetools_commit") -Value $latestSha -NoNewline -Encoding ASCII
    }
} finally {
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "      Installed source to: $RepoDir"

# ---- Step 3: Create isolated Python 3.10 environment ----
Write-Host ""
Write-Host "[3/4] Setting up Python 3.10 & scientific packages (first run takes ~1-2 min)..."
& $uvExe venv --python 3.10 --allow-existing $VenvDir
$pyExe = Join-Path $VenvDir "Scripts\python.exe"
& $uvExe pip install --python $pyExe -r (Join-Path $RepoDir "requirements.txt")
& $uvExe pip install --python $pyExe --no-deps -e $RepoDir

$cfg = "`$GitHubRepo = '$GitHubRepo'`r`n`$Branch = '$Branch'`r`n`$Port = 5006`r`n"
Set-Content -Path (Join-Path $AppSupport "config.ps1") -Value $cfg -Encoding UTF8

# ---- Step 4: Create CEtools Desktop shortcut ----
Write-Host ""
Write-Host "[4/4] Creating CEtools shortcut on your Desktop..."
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoDir "windows\create_shortcut.ps1") "" $pyExe

Write-Host ""
Write-Host "============================================================"
Write-Host "  Installation complete!"
Write-Host "  You can now double-click CEtools on your Desktop anytime."
Write-Host "============================================================"

$ans = [System.Windows.Forms.MessageBox]::Show(
    "CEtools is now installed on your Desktop!`r`n`r`nDouble-click the CEtools icon on your Desktop anytime to launch it (it will automatically check for updates).`r`n`r`nLaunch CEtools now?",
    "CEtools Installed",
    [System.Windows.Forms.MessageBoxButtons]::YesNo,
    [System.Windows.Forms.MessageBoxIcon]::Information
)
if ($ans -eq [System.Windows.Forms.DialogResult]::Yes) {
    Start-Process (Join-Path ([Environment]::GetFolderPath("Desktop")) "CEtools.lnk")
}
