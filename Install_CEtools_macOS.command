#!/usr/bin/env bash
# ==============================================================================
# CEtools One-Click macOS Installer
# Send this single file to any Mac user. Double-click it once to install CEtools
# and place a clickable CEtools.app icon on the Desktop (no Conda or Git needed).
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

GITHUB_REPO="nastyagrebin/capillaryElectrophoresis_app"
BRANCH="${CETOOLS_BRANCH:-main}"

APP_SUPPORT="$HOME/Library/Application Support/CEtools"
REPO_DIR="$APP_SUPPORT/repo"
VENV_DIR="$APP_SUPPORT/.venv"
DESKTOP_APP="$HOME/Desktop/CEtools.app"

echo "============================================================"
echo "  CEtools — One-Click macOS Installer"
echo "============================================================"
echo ""
echo "This will set up CEtools automatically and add a clickable"
echo "CEtools icon to your Desktop. No admin password required."
echo ""

mkdir -p "$APP_SUPPORT"

# ---- Step 1: Ensure uv is installed ----
echo "[1/4] Checking Python manager (uv)..."
if ! command -v uv >/dev/null 2>&1; then
    echo "      Installing uv (standalone Python manager)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
echo "      Found uv: $(command -v uv)"

# ---- Step 2: Download CEtools from GitHub ----
echo ""
echo "[2/4] Downloading CEtools (${BRANCH}) from GitHub..."
LATEST_SHA="$(curl -fsSL --max-time 10 -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/${GITHUB_REPO}/commits/${BRANCH}" 2>/dev/null \
    | sed -n 's/.*"sha":[[:space:]]*"\([0-9a-f]\{40\}\)".*/\1/p' | head -n 1 || true)"

TMP_DIR="$(mktemp -d /tmp/cetools_install_XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

curl -fsSL "https://github.com/${GITHUB_REPO}/archive/refs/heads/${BRANCH}.tar.gz" -o "$TMP_DIR/src.tar.gz"
tar -xzf "$TMP_DIR/src.tar.gz" -C "$TMP_DIR"
EXTRACTED="$(find "$TMP_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"

if [[ -z "$EXTRACTED" || ! -f "$EXTRACTED/app/app.py" ]]; then
    echo "ERROR: Downloaded archive did not contain app/app.py."
    osascript -e 'display dialog "CEtools download failed. Please check your internet connection and try again." with title "CEtools Installer" buttons {"OK"} default button "OK" with icon stop' >/dev/null 2>&1 || true
    exit 1
fi

rm -rf "${REPO_DIR}.old"
if [[ -d "$REPO_DIR" ]]; then
    mv "$REPO_DIR" "${REPO_DIR}.old"
fi
mv "$EXTRACTED" "$REPO_DIR"
rm -rf "${REPO_DIR}.old"

if [[ -n "$LATEST_SHA" ]]; then
    echo "$LATEST_SHA" > "$REPO_DIR/.cetools_commit"
fi
echo "      Installed source to: $REPO_DIR"

# ---- Step 3: Create isolated Python 3.10 environment ----
echo ""
echo "[3/4] Setting up Python 3.10 & scientific packages (first run takes ~1-2 min)..."
uv venv --python 3.10 --allow-existing "$VENV_DIR"
uv pip install --python "$VENV_DIR/bin/python" -r "$REPO_DIR/requirements.txt"
uv pip install --python "$VENV_DIR/bin/python" --no-deps -e "$REPO_DIR"

# Save branch config if non-default
cat > "$APP_SUPPORT/config.env" <<EOF
GITHUB_REPO="${GITHUB_REPO}"
BRANCH="${BRANCH}"
PORT="5006"
EOF

# ---- Step 4: Build CEtools.app on Desktop ----
echo ""
echo "[4/4] Creating CEtools.app on your Desktop..."
bash "$REPO_DIR/macos/build_macos_app.sh" "$DESKTOP_APP" "" "$VENV_DIR/bin/python"

echo ""
echo "============================================================"
echo "  Installation complete!"
echo "  You can now double-click CEtools on your Desktop anytime."
echo "============================================================"

CHOICE="$(osascript -e 'button returned of (display dialog "CEtools is now installed on your Desktop!\n\nDouble-click the CEtools icon on your Desktop anytime to launch it (it will automatically check for updates)." with title "CEtools Installed" buttons {"Close", "Launch CEtools Now"} default button "Launch CEtools Now" with icon note)' 2>/dev/null || echo "Close")"

if [[ "$CHOICE" == "Launch CEtools Now" ]]; then
    open "$DESKTOP_APP"
fi
