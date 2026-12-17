#!/usr/bin/env bash
# ==============================================================================
# CEtools macOS Desktop Launcher & Auto-Updater
# Runs inside CEtools.app/Contents/MacOS/CEtools (no Terminal window required).
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

APP_SUPPORT="$HOME/Library/Application Support/CEtools"
LOG_DIR="$HOME/Library/Logs/CEtools"
LOG_FILE="$LOG_DIR/launcher.log"
PID_FILE="$APP_SUPPORT/server.pid"
CONFIG_FILE="$APP_SUPPORT/config.env"

GITHUB_REPO="nastyagrebin/capillaryElectrophoresis_app"
BRANCH="main"
PORT="5006"
REPO_DIR="$APP_SUPPORT/repo"
VENV_DIR="$APP_SUPPORT/.venv"

mkdir -p "$APP_SUPPORT" "$LOG_DIR"
cd "$APP_SUPPORT"
exec >>"$LOG_FILE" 2>&1
echo "================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] CEtools launcher started"

# Optional user/dev overrides
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESOURCES_DIR="$(cd "$SCRIPT_DIR/../Resources" 2>/dev/null && pwd || true)"
if [[ -n "$RESOURCES_DIR" && -f "$RESOURCES_DIR/repo_path.txt" ]]; then
    CUSTOM_REPO="$(tr -d '\r\n' < "$RESOURCES_DIR/repo_path.txt")"
    if [[ -n "$CUSTOM_REPO" && -d "$CUSTOM_REPO" ]]; then
        REPO_DIR="$CUSTOM_REPO"
    fi
fi
if [[ -f "$CONFIG_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
fi

URL="http://localhost:${PORT}/app"

notify() {
    local msg="$1"
    osascript -e "display notification \"${msg//\"/\\\"}\" with title \"CEtools\"" >/dev/null 2>&1 || true
}

alert_error() {
    local msg="$1"
    echo "[ERROR] $msg"
    osascript -e "display dialog \"${msg//\"/\\\"}\n\nLog file:\n${LOG_FILE}\" with title \"CEtools Error\" buttons {\"Open Log\", \"OK\"} default button \"OK\" with icon stop" >/tmp/cetools_err_btn.txt 2>/dev/null || true
    if grep -q "Open Log" /tmp/cetools_err_btn.txt 2>/dev/null; then
        open "$LOG_FILE" || true
    fi
    rm -f /tmp/cetools_err_btn.txt
}

# 1. Check if CEtools is already running on PORT (fast TCP check — does not spawn a Panel session)
stop_running_server() {
    if [[ -f "$PID_FILE" ]]; then
        local old_pid
        old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
        if [[ -n "$old_pid" ]]; then
            kill "$old_pid" 2>/dev/null || true
        fi
        rm -f "$PID_FILE"
    fi
    local port_pids
    port_pids="$(lsof -ti tcp:"$PORT" 2>/dev/null || true)"
    if [[ -n "$port_pids" ]]; then
        kill $port_pids 2>/dev/null || true
    fi
    sleep 1
}

if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then
    echo "CEtools is already running at $URL"
    CHOICE="$(osascript -e "button returned of (display dialog \"CEtools is already running at:\n${URL}\" with title \"CEtools\" buttons {\"Quit Server\", \"Restart & Check Updates\", \"Open in Browser\"} default button \"Open in Browser\" with icon note)" 2>/dev/null || echo "Open in Browser")"
    if [[ "$CHOICE" == "Quit Server" ]]; then
        stop_running_server
        notify "CEtools server stopped."
        echo "Stopped CEtools server."
        exit 0
    elif [[ "$CHOICE" == "Restart & Check Updates" ]]; then
        echo "User chose Restart & Check Updates — stopping running server..."
        stop_running_server
    else
        open "$URL"
        exit 0
    fi
fi

# 2. Locate Python executable (prefer self-contained uv venv, then conda cetools-app)
PYTHON_BIN=""
PANEL_BIN=""
if [[ -x "$VENV_DIR/bin/python" ]]; then
    PYTHON_BIN="$VENV_DIR/bin/python"
    PANEL_BIN="$VENV_DIR/bin/panel"
else
    for candidate in \
        "$HOME/anaconda3/envs/cetools-app/bin/python" \
        "$HOME/miniconda3/envs/cetools-app/bin/python" \
        "$HOME/miniforge3/envs/cetools-app/bin/python" \
        "$HOME/mambaforge/envs/cetools-app/bin/python" \
        "/opt/homebrew/Caskroom/miniforge/base/envs/cetools-app/bin/python"; do
        if [[ -x "$candidate" ]]; then
            PYTHON_BIN="$candidate"
            PANEL_BIN="$(dirname "$candidate")/panel"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
    alert_error "CEtools Python environment was not found.\n\nPlease double-click Install_CEtools_macOS.command to set up CEtools automatically."
    exit 1
fi
if [[ ! -f "$REPO_DIR/app/app.py" ]]; then
    alert_error "CEtools application files were not found at:\n${REPO_DIR}\n\nPlease double-click Install_CEtools_macOS.command to reinstall."
    exit 1
fi

echo "Using REPO_DIR=$REPO_DIR"
echo "Using PYTHON_BIN=$PYTHON_BIN"

# 3. Helper to detect whether git is actually installed (avoiding Xcode CLT popup)
has_real_git() {
    xcode-select -p >/dev/null 2>&1 && command -v git >/dev/null 2>&1
}

# 4. Check GitHub for updates (fast 4s timeout; silently skipped if offline)
check_and_prompt_update() {
    local local_sha=""
    if [[ -d "$REPO_DIR/.git" ]] && has_real_git; then
        local_sha="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || true)"
    elif [[ -f "$REPO_DIR/.cetools_commit" ]]; then
        local_sha="$(tr -d '\r\n' < "$REPO_DIR/.cetools_commit")"
    fi

    local api_json=""
    api_json="$(curl -fsSL --max-time 4 -H "Accept: application/vnd.github+json" "https://api.github.com/repos/${GITHUB_REPO}/commits/${BRANCH}" 2>/dev/null || true)"
    if [[ -z "$api_json" ]]; then
        echo "Update check skipped (offline or GitHub unreachable)."
        return 0
    fi

    local remote_info=""
    remote_info="$("$PYTHON_BIN" -c '
import json, sys
try:
    d = json.loads(sys.stdin.read())
    sha = d.get("sha", "")
    msg = (d.get("commit", {}).get("message", "") or "").splitlines()[0][:80]
    msg = msg.replace("\"", "").replace("\\", "")
    print(f"{sha}\t{msg}")
except Exception:
    pass
' <<< "$api_json" 2>/dev/null || true)"

    local remote_sha="${remote_info%%$'\t'*}"
    local remote_msg="${remote_info#*$'\t'}"

    if [[ -z "$remote_sha" || "$remote_sha" == "$local_sha" ]]; then
        echo "CEtools is up to date (${local_sha:0:7})."
        return 0
    fi

    echo "Update available: local=${local_sha:0:7} remote=${remote_sha:0:7} ($remote_msg)"
    local short_sha="${remote_sha:0:7}"
    local choice=""
    choice="$(osascript -e "button returned of (display dialog \"A newer version of CEtools is available on GitHub.\n\nLatest (${short_sha}): ${remote_msg}\n\nWould you like to update now before launching?\" with title \"CEtools Update Available\" buttons {\"Launch Current\", \"Update & Launch\"} default button \"Update & Launch\" with icon note)" 2>/dev/null || echo "Launch Current")"

    if [[ "$choice" != "Update & Launch" ]]; then
        echo "User chose to skip update."
        return 0
    fi

    notify "Updating CEtools from GitHub..."
    echo "Updating CEtools to $short_sha..."

    local updated=0
    if [[ -d "$REPO_DIR/.git" ]]; then
        if has_real_git; then
            # Ignore tracked __pycache__/*.pyc changes when checking cleanliness
            if git -C "$REPO_DIR" diff --quiet -- ':!*.pyc' 2>/dev/null; then
                if git -C "$REPO_DIR" fetch origin "$BRANCH" && git -C "$REPO_DIR" pull --ff-only origin "$BRANCH"; then
                    updated=1
                else
                    echo "git pull failed; launching current local checkout."
                fi
            else
                echo "Local git repo has uncommitted source edits; skipping git pull to protect local work."
                osascript -e 'display dialog "Your local git repo has uncommitted edits, so auto-update was skipped to protect your work. Launching current version." with title "CEtools" buttons {"OK"} default button "OK"' >/dev/null 2>&1 || true
                return 0
            fi
        else
            echo "Repo is a .git checkout without git CLI; launching current version."
            return 0
        fi
    else
        local tmp_dir
        tmp_dir="$(mktemp -d /tmp/cetools_update_XXXXXX)"
        if curl -fsSL --max-time 45 "https://github.com/${GITHUB_REPO}/archive/refs/heads/${BRANCH}.tar.gz" -o "$tmp_dir/src.tar.gz" \
           && tar -xzf "$tmp_dir/src.tar.gz" -C "$tmp_dir"; then
            local extracted
            extracted="$(find "$tmp_dir" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
            if [[ -n "$extracted" && -f "$extracted/app/app.py" ]]; then
                rm -rf "${REPO_DIR}.old" 2>/dev/null || true
                if mv "$REPO_DIR" "${REPO_DIR}.old" 2>/dev/null && mv "$extracted" "$REPO_DIR" 2>/dev/null; then
                    rm -rf "${REPO_DIR}.old" 2>/dev/null || true
                    updated=1
                else
                    # Restore if partial move occurred
                    if [[ ! -d "$REPO_DIR" && -d "${REPO_DIR}.old" ]]; then
                        mv "${REPO_DIR}.old" "$REPO_DIR" 2>/dev/null || true
                    fi
                    echo "Failed to swap REPO_DIR during tarball update (permissions?); launching current version."
                fi
            fi
        fi
        rm -rf "$tmp_dir" 2>/dev/null || true
    fi

    if [[ "$updated" -eq 1 ]]; then
        echo "$remote_sha" > "$REPO_DIR/.cetools_commit"
        # Keep CEtools.app's own launcher up to date with future fixes
        if [[ -f "$REPO_DIR/macos/launcher.sh" && -w "$0" ]]; then
            cp "$REPO_DIR/macos/launcher.sh" "$0" 2>/dev/null || true
            chmod +x "$0" 2>/dev/null || true
        fi
        echo "Syncing Python dependencies..."
        if command -v uv >/dev/null 2>&1 && [[ -x "$VENV_DIR/bin/python" ]]; then
            uv pip install --python "$PYTHON_BIN" -r "$REPO_DIR/requirements.txt" || true
            uv pip install --python "$PYTHON_BIN" --no-deps -e "$REPO_DIR" || true
        else
            "$PYTHON_BIN" -m pip install -q -r "$REPO_DIR/requirements.txt" || true
            "$PYTHON_BIN" -m pip install -q --no-deps -e "$REPO_DIR" || true
        fi
        notify "CEtools updated to ${short_sha}! Launching..."
        echo "Update complete."
    else
        osascript -e 'display dialog "Could not download the update right now. Launching your current version of CEtools instead." with title "CEtools Update" buttons {"OK"} default button "OK"' >/dev/null 2>&1 || true
    fi
}

check_and_prompt_update

# 5. Launch Panel server in background
# Always invoke via "$PYTHON_BIN" -m panel (never "$PANEL_BIN"), because Unix
# #! shebangs inside venv/bin/panel fail when the path contains spaces (e.g. "Application Support").
notify "Starting CEtools..."
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR/app:$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

nohup "$PYTHON_BIN" -m panel serve "$REPO_DIR/app/app.py" \
    --port "$PORT" \
    --websocket-max-message-size 104857600 \
    --allow-websocket-origin="localhost:${PORT}" \
    --allow-websocket-origin="127.0.0.1:${PORT}" \
    >>"$LOG_FILE" 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
echo "Launched Panel server PID=$SERVER_PID on port $PORT"

# 6. Wait for server TCP port readiness (does not trigger premature Panel session loads), then open browser
READY=0
for _ in $(seq 1 60); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
    fi
    if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 0.5
done

if [[ "$READY" -eq 1 ]]; then
    echo "Server ready at $URL — opening browser."
    open "$URL"
else
    LAST_ERR="$(tail -n 6 "$LOG_FILE" 2>/dev/null | tr '"' "'" | tr '\n' ' ' | cut -c1-240)"
    alert_error "CEtools failed to start.\n\nDetails: ${LAST_ERR}"
    exit 1
fi
