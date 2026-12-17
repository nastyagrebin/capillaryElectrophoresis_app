# ==============================================================================
# CEtools Windows Desktop Launcher & Auto-Updater (PowerShell 5.1+)
# Launched silently via CEtools_hidden.vbs (no console window shown).
# ==============================================================================
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

Add-Type -AssemblyName System.Windows.Forms

$AppSupport = Join-Path $env:LOCALAPPDATA "CEtools"
$RepoDir    = Join-Path $AppSupport "repo"
$VenvDir    = Join-Path $AppSupport ".venv"
$LogFile    = Join-Path $AppSupport "launcher.log"
$PidFile    = Join-Path $AppSupport "server.pid"
$ConfigFile = Join-Path $AppSupport "config.ps1"

$GitHubRepo = "nastyagrebin/capillaryElectrophoresis_app"
$Branch     = "main"
$Port       = 5006

New-Item -ItemType Directory -Force -Path $AppSupport | Out-Null
Set-Location $AppSupport

function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $LogFile -Value "[$ts] $Message" -Encoding UTF8
}

function Show-ErrorDialog {
    param([string]$Message)
    Write-Log "ERROR: $Message"
    $res = [System.Windows.Forms.MessageBox]::Show(
        "$Message`r`n`r`nLog file: $LogFile`r`n`r`nOpen the log file now?",
        "CEtools Error",
        [System.Windows.Forms.MessageBoxButtons]::YesNo,
        [System.Windows.Forms.MessageBoxIcon]::Error
    )
    if ($res -eq [System.Windows.Forms.DialogResult]::Yes -and (Test-Path $LogFile)) {
        Start-Process notepad.exe -ArgumentList "`"$LogFile`""
    }
}

function Test-PortOpen {
    param([int]$TargetPort)
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $iar = $client.BeginConnect("127.0.0.1", $TargetPort, $null, $null)
        $wait = $iar.AsyncWaitHandle.WaitOne(300, $false)
        if ($wait -and $client.Connected) {
            $client.EndConnect($iar)
            $client.Close()
            return $true
        }
        $client.Close()
        return $false
    } catch {
        return $false
    }
}

Write-Log "================================================================"
Write-Log "CEtools Windows launcher started"

# Ensure uv / local bin are on PATH
$uvBins = @(
    (Join-Path $env:USERPROFILE ".local\bin"),
    (Join-Path $env:USERPROFILE ".cargo\bin")
)
foreach ($b in $uvBins) {
    if ((Test-Path $b) -and ($env:PATH -notlike "*$b*")) {
        $env:PATH = "$b;$env:PATH"
    }
}

if (Test-Path $ConfigFile) {
    . $ConfigFile
}

$Url = "http://localhost:${Port}/app"

# 1. Single-instance check (fast TCP check; does not trigger premature Panel session)
if (Test-PortOpen -TargetPort $Port) {
    Write-Log "CEtools is already running at $Url"
    $ans = [System.Windows.Forms.MessageBox]::Show(
        "CEtools is already running at:`r`n$Url`r`n`r`nClick YES to open CEtools in your browser.`r`nClick NO to restart & check for updates.`r`nClick CANCEL to quit the background server.",
        "CEtools",
        [System.Windows.Forms.MessageBoxButtons]::YesNoCancel,
        [System.Windows.Forms.MessageBoxIcon]::Information
    )
    if ($ans -eq [System.Windows.Forms.DialogResult]::Yes) {
        Start-Process $Url
        exit 0
    } else {
        if (Test-Path $PidFile) {
            $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
            if ($oldPid -match '^\d+$') {
                Stop-Process -Id ([int]$oldPid) -Force -ErrorAction SilentlyContinue
            }
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        }
        try {
            $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
            foreach ($c in $conns) {
                Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
            }
        } catch {}
        Start-Sleep -Seconds 1
        Write-Log "Stopped CEtools server."
        if ($ans -eq [System.Windows.Forms.DialogResult]::Cancel) {
            [System.Windows.Forms.MessageBox]::Show(
                "CEtools server has been stopped.",
                "CEtools",
                [System.Windows.Forms.MessageBoxButtons]::OK,
                [System.Windows.Forms.MessageBoxIcon]::Information
            ) | Out-Null
            exit 0
        }
        Write-Log "Restarting & checking for updates..."
    }
}

# 2. Locate Python & Panel executables
$PythonBin = Join-Path $VenvDir "Scripts\python.exe"
$PanelBin  = Join-Path $VenvDir "Scripts\panel.exe"

if (-not (Test-Path $PythonBin)) {
    $condaCandidates = @(
        (Join-Path $env:USERPROFILE "anaconda3\envs\cetools-app\python.exe"),
        (Join-Path $env:USERPROFILE "miniconda3\envs\cetools-app\python.exe"),
        (Join-Path $env:USERPROFILE "miniforge3\envs\cetools-app\python.exe"),
        (Join-Path $env:LOCALAPPDATA "miniforge3\envs\cetools-app\python.exe")
    )
    foreach ($cand in $condaCandidates) {
        if (Test-Path $cand) {
            $PythonBin = $cand
            $PanelBin  = Join-Path (Split-Path $cand -Parent) "Scripts\panel.exe"
            break
        }
    }
}

if (-not (Test-Path $PythonBin)) {
    Show-ErrorDialog "CEtools Python environment was not found.`r`nPlease double-click Install_CEtools_Windows.bat to set up CEtools automatically."
    exit 1
}

$AppEntry = Join-Path $RepoDir "app\app.py"
if (-not (Test-Path $AppEntry)) {
    Show-ErrorDialog "CEtools application files were not found at:`r`n$RepoDir`r`nPlease double-click Install_CEtools_Windows.bat to reinstall."
    exit 1
}

Write-Log "Using RepoDir=$RepoDir"
Write-Log "Using PythonBin=$PythonBin"

# 3. Check GitHub for updates (fast 4s timeout; silently skipped if offline)
try {
    $localSha = ""
    $commitFile = Join-Path $RepoDir ".cetools_commit"
    if (Test-Path $commitFile) {
        $localSha = (Get-Content $commitFile -Raw -ErrorAction SilentlyContinue).Trim()
    } elseif ((Test-Path (Join-Path $RepoDir ".git")) -and (Get-Command git -ErrorAction SilentlyContinue)) {
        $localSha = (& git -C $RepoDir rev-parse HEAD 2>$null).Trim()
    }

    $headers = @{ "Accept" = "application/vnd.github+json"; "User-Agent" = "CEtools-Launcher" }
    $apiUrl  = "https://api.github.com/repos/$GitHubRepo/commits/$Branch"
    $resp    = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 4 -ErrorAction Stop

    $remoteSha = [string]$resp.sha
    $remoteMsg = ([string]$resp.commit.message -split "`r?`n")[0]
    if ($remoteMsg.Length -gt 80) { $remoteMsg = $remoteMsg.Substring(0, 80) }

    if ($remoteSha -and ($remoteSha -ne $localSha)) {
        $shortSha = $remoteSha.Substring(0, 7)
        Write-Log "Update available: local=$localSha remote=$remoteSha ($remoteMsg)"
        $choice = [System.Windows.Forms.MessageBox]::Show(
            "A newer version of CEtools is available on GitHub.`r`n`r`nLatest ($shortSha): $remoteMsg`r`n`r`nWould you like to update now before launching?",
            "CEtools Update Available",
            [System.Windows.Forms.MessageBoxButtons]::YesNo,
            [System.Windows.Forms.MessageBoxIcon]::Question
        )
        if ($choice -eq [System.Windows.Forms.DialogResult]::Yes) {
            Write-Log "Updating CEtools to $shortSha..."
            $updated = $false
            if (Test-Path (Join-Path $RepoDir ".git")) {
                if (Get-Command git -ErrorAction SilentlyContinue) {
                    $dirty = & git -C $RepoDir diff --name-only -- ':(exclude)*.pyc' 2>$null
                    if (-not $dirty) {
                        & git -C $RepoDir fetch origin $Branch 2>&1 | Out-File -Append -FilePath $LogFile -Encoding UTF8
                        & git -C $RepoDir pull --ff-only origin $Branch 2>&1 | Out-File -Append -FilePath $LogFile -Encoding UTF8
                        if ($LASTEXITCODE -eq 0) { $updated = $true }
                    } else {
                        Write-Log "Local git repo has uncommitted source edits; skipping auto-update to protect local work."
                        [System.Windows.Forms.MessageBox]::Show(
                            "Your local git repo has uncommitted edits, so auto-update was skipped to protect your work. Launching current version.",
                            "CEtools",
                            [System.Windows.Forms.MessageBoxButtons]::OK,
                            [System.Windows.Forms.MessageBoxIcon]::Information
                        ) | Out-Null
                    }
                }
            } else {
                $tmpDir = Join-Path $env:TEMP ("cetools_update_" + [Guid]::NewGuid().ToString("N"))
                New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
                try {
                    $zipPath = Join-Path $tmpDir "src.zip"
                    $zipUrl  = "https://github.com/$GitHubRepo/archive/refs/heads/$Branch.zip"
                    Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -TimeoutSec 45 -UseBasicParsing
                    Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force
                    $extracted = Get-ChildItem -Path $tmpDir -Directory | Select-Object -First 1
                    if ($extracted -and (Test-Path (Join-Path $extracted.FullName "app\app.py"))) {
                        $backupDir = "$RepoDir.old"
                        if (Test-Path $backupDir) { Remove-Item $backupDir -Recurse -Force -ErrorAction SilentlyContinue }
                        if (Test-Path $RepoDir) { Move-Item $RepoDir $backupDir -Force }
                        Move-Item $extracted.FullName $RepoDir -Force
                        if (Test-Path $backupDir) { Remove-Item $backupDir -Recurse -Force -ErrorAction SilentlyContinue }
                        $updated = $true
                    }
                } catch {
                    Write-Log "Update failed: $_"
                    if (-not (Test-Path $RepoDir) -and (Test-Path "$RepoDir.old")) {
                        Move-Item "$RepoDir.old" $RepoDir -Force -ErrorAction SilentlyContinue
                    }
                    [System.Windows.Forms.MessageBox]::Show(
                        "Could not download the update right now. Launching your current version of CEtools instead.",
                        "CEtools Update",
                        [System.Windows.Forms.MessageBoxButtons]::OK,
                        [System.Windows.Forms.MessageBoxIcon]::Warning
                    ) | Out-Null
                } finally {
                    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
                }
            }

            if ($updated) {
                Set-Content -Path (Join-Path $RepoDir ".cetools_commit") -Value $remoteSha -NoNewline -Encoding ASCII
                $newLauncher = Join-Path $RepoDir "windows\launcher.ps1"
                if (Test-Path $newLauncher) {
                    Copy-Item -Path $newLauncher -Destination (Join-Path $AppSupport "launcher.ps1") -Force -ErrorAction SilentlyContinue
                }
                Write-Log "Syncing Python dependencies..."
                $reqFile = Join-Path $RepoDir "requirements.txt"
                $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
                if ($uvCmd -and (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
                    & $uvCmd.Source pip install --python $PythonBin -r $reqFile 2>&1 | Out-File -Append -FilePath $LogFile -Encoding UTF8
                    & $uvCmd.Source pip install --python $PythonBin --no-deps -e $RepoDir 2>&1 | Out-File -Append -FilePath $LogFile -Encoding UTF8
                } else {
                    & $PythonBin -m pip install -q -r $reqFile 2>&1 | Out-File -Append -FilePath $LogFile -Encoding UTF8
                    & $PythonBin -m pip install -q --no-deps -e $RepoDir 2>&1 | Out-File -Append -FilePath $LogFile -Encoding UTF8
                }
                Write-Log "Update to $shortSha complete."
            }
        } else {
            Write-Log "User skipped update."
        }
    } else {
        Write-Log "CEtools is up to date."
    }
} catch {
    Write-Log "Update check skipped (offline or GitHub unreachable): $_"
}

# 4. Launch Panel server silently in background
$env:PYTHONPATH = "$(Join-Path $RepoDir 'app');$(Join-Path $RepoDir 'src')"
$ServerLogOut   = Join-Path $AppSupport "server_out.log"
$ServerLogErr   = Join-Path $AppSupport "server_err.log"

$serveArgs = @(
    "serve", "`"$(Join-Path $RepoDir 'app\app.py')`"",
    "--port", "$Port",
    "--websocket-max-message-size", "104857600",
    "--allow-websocket-origin=localhost:$Port",
    "--allow-websocket-origin=127.0.0.1:$Port"
)

$pyArgs = @("-m", "panel") + $serveArgs
$proc = Start-Process -FilePath $PythonBin -ArgumentList $pyArgs -WorkingDirectory $RepoDir `
    -WindowStyle Hidden -RedirectStandardOutput $ServerLogOut -RedirectStandardError $ServerLogErr -PassThru

Set-Content -Path $PidFile -Value $proc.Id -Encoding ASCII
Write-Log "Launched Panel server PID=$($proc.Id) on port $Port"

# 5. Wait for TCP port readiness (up to 30 seconds), then open browser
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    if ($proc.HasExited) { break }
    if (Test-PortOpen -TargetPort $Port) {
        $ready = $true
        break
    }
    Start-Sleep -Milliseconds 500
}

if ($ready) {
    Write-Log "Server ready at $Url - opening browser."
    Start-Process $Url
} else {
    $errSnippet = ""
    if (Test-Path $ServerLogErr) {
        Write-Log "Server stderr tail:"
        $tailLines = @(Get-Content $ServerLogErr -Tail 25 -ErrorAction SilentlyContinue)
        $tailLines | ForEach-Object { Write-Log $_ }
        $errSnippet = ($tailLines | Select-Object -Last 6) -join "`r`n"
    }
    $errMsg = if ($errSnippet) { "CEtools failed to start.`r`n`r`nDetails:`r`n$errSnippet" } else { "CEtools failed to start within 30 seconds." }
    Show-ErrorDialog $errMsg
    exit 1
}
