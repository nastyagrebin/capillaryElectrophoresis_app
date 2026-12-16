# ==============================================================================
# Build CEtools Desktop Shortcut on Windows (with custom .ico & zero-flash VBS)
# Usage:
#   powershell -ExecutionPolicy Bypass -File windows\create_shortcut.ps1 [OptionalRepoDir] [OptionalPythonBin]
# ==============================================================================
param(
    [string]$PinnedRepoDir = "",
    [string]$PythonBin = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot   = Split-Path -Parent $ScriptDir
$AppSupport = Join-Path $env:LOCALAPPDATA "CEtools"
New-Item -ItemType Directory -Force -Path $AppSupport | Out-Null

$LauncherDst = Join-Path $AppSupport "launcher.ps1"
$VbsDst      = Join-Path $AppSupport "CEtools_hidden.vbs"
$IconDst     = Join-Path $AppSupport "CEtools.ico"
$ConfigDst   = Join-Path $AppSupport "config.ps1"

Copy-Item -Path (Join-Path $ScriptDir "launcher.ps1") -Destination $LauncherDst -Force

if ($PinnedRepoDir -and (Test-Path $PinnedRepoDir)) {
    $escaped = $PinnedRepoDir.Replace("'", "''")
    Set-Content -Path $ConfigDst -Value "`$RepoDir = '$escaped'" -Encoding UTF8
}

# Locate Python for icon generation if not provided
if (-not $PythonBin) {
    $candidates = @(
        (Join-Path $AppSupport ".venv\Scripts\python.exe"),
        (Join-Path $env:USERPROFILE "anaconda3\envs\cetools-app\python.exe"),
        (Join-Path $env:USERPROFILE "miniconda3\envs\cetools-app\python.exe"),
        (Join-Path $env:USERPROFILE "miniforge3\envs\cetools-app\python.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $PythonBin = $c; break }
    }
}

if ($PythonBin -and (Test-Path $PythonBin)) {
    try {
        & $PythonBin (Join-Path $ScriptDir "make_icon.py") $IconDst
    } catch {
        Write-Warning "Could not generate custom icon; using default Windows icon."
    }
}

# Create silent VBS wrapper so double-clicking Desktop shortcut never flashes a console window
$vbsContent = @"
Set shell = CreateObject("WScript.Shell")
cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""$LauncherDst"""
shell.Run cmd, 0, False
"@
Set-Content -Path $VbsDst -Value $vbsContent -Encoding ASCII

# Create Desktop shortcut (.lnk)
$DesktopDir   = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "CEtools.lnk"

$wsh = New-Object -ComObject WScript.Shell
$sc  = $wsh.CreateShortcut($ShortcutPath)
$sc.TargetPath       = "wscript.exe"
$sc.Arguments        = "//B `"$VbsDst`""
$sc.WorkingDirectory = $AppSupport
$sc.Description      = "CEtools Electropherogram Analysis Pipeline"
if (Test-Path $IconDst) {
    $sc.IconLocation = "$IconDst,0"
}
$sc.Save()

Write-Host "Created Desktop shortcut: $ShortcutPath"
