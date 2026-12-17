#!/usr/bin/env bash
# ==============================================================================
# Build CEtools.app macOS Desktop Application Bundle
# Usage:
#   ./macos/build_macos_app.sh [TARGET_APP_PATH] [OPTIONAL_REPO_PATH] [OPTIONAL_PYTHON_BIN]
# Example:
#   ./macos/build_macos_app.sh "$HOME/Desktop/CEtools.app"
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TARGET_APP="${1:-$HOME/Desktop/CEtools.app}"
PINNED_REPO="${2:-}"
PYTHON_BIN="${3:-}"

if [[ -z "$PYTHON_BIN" ]]; then
    for cand in \
        "$HOME/Library/Application Support/CEtools/.venv/bin/python" \
        "$HOME/anaconda3/envs/cetools-app/bin/python" \
        "$HOME/miniconda3/envs/cetools-app/bin/python" \
        "$HOME/miniforge3/envs/cetools-app/bin/python" \
        "$(command -v python3 2>/dev/null || true)"; do
        if [[ -n "$cand" && -x "$cand" ]]; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi

echo "Building macOS app bundle at: $TARGET_APP"
rm -rf "$TARGET_APP"
mkdir -p "$TARGET_APP/Contents/MacOS" "$TARGET_APP/Contents/Resources"

# Copy launcher executable
cp "$SCRIPT_DIR/launcher.sh" "$TARGET_APP/Contents/MacOS/CEtools"
chmod +x "$TARGET_APP/Contents/MacOS/CEtools"

# Optionally pin a specific repo path (useful for local testing)
if [[ -n "$PINNED_REPO" ]]; then
    printf '%s\n' "$PINNED_REPO" > "$TARGET_APP/Contents/Resources/repo_path.txt"
fi

# Generate custom AppIcon.icns if matplotlib is available
if [[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/make_icon.py" "$TARGET_APP/Contents/Resources/AppIcon.icns" || \
        echo "Warning: Could not generate custom icon; using default macOS app icon."
fi

# Write Info.plist
cat > "$TARGET_APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>CEtools</string>
    <key>CFBundleExecutable</key>
    <string>CEtools</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>org.cetools.electropherogram</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>CEtools</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>3.1.0</string>
    <key>CFBundleVersion</key>
    <string>3.1.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

# Refresh Finder icon cache
touch "$TARGET_APP"
echo "Done! Built: $TARGET_APP"
