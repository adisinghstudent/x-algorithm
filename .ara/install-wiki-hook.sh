#!/usr/bin/env bash
# install-wiki-hook.sh — Install a git post-commit hook that syncs the wiki.
#
# Usage: bash .ara/install-wiki-hook.sh [--repo-root PATH]
#
# What this does:
#   1. Writes .git/hooks/post-commit (creates or appends)
#   2. Makes it executable
#   3. Prints instructions for the launchd plist

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && git rev-parse --show-toplevel 2>/dev/null || pwd)}"

HOOK_PATH="$REPO_ROOT/.git/hooks/post-commit"
SYNC_SCRIPT=".ara/sync-wiki.py"

# Build the hook snippet
HOOK_SNIPPET=$(cat <<'HOOK'
# --- ara wiki sync (added by .ara/install-wiki-hook.sh) ---
_ARA_WIKI_SCRIPT="$(git rev-parse --show-toplevel)/.ara/sync-wiki.py"
if [ -f "$_ARA_WIKI_SCRIPT" ]; then
    python3 "$_ARA_WIKI_SCRIPT" --auto-commit 2>&1 | sed 's/^/[post-commit] /' &
fi
# --- end ara wiki sync ---
HOOK
)

if [ -f "$HOOK_PATH" ]; then
    # Check if already installed
    if grep -q "ara wiki sync" "$HOOK_PATH" 2>/dev/null; then
        echo "[install-wiki-hook] Hook already installed at $HOOK_PATH"
    else
        echo "" >> "$HOOK_PATH"
        echo "$HOOK_SNIPPET" >> "$HOOK_PATH"
        echo "[install-wiki-hook] Appended wiki sync to existing hook at $HOOK_PATH"
    fi
else
    echo "#!/usr/bin/env bash" > "$HOOK_PATH"
    echo "" >> "$HOOK_PATH"
    echo "$HOOK_SNIPPET" >> "$HOOK_PATH"
    echo "[install-wiki-hook] Created new hook at $HOOK_PATH"
fi

chmod +x "$HOOK_PATH"
echo "[install-wiki-hook] Hook is executable."
echo ""
echo "Next steps:"
echo "  1. To also run daily staleness checks, install the launchd plist:"
echo "     cp '$SCRIPT_DIR/com.ara.wiki-sync.plist' ~/Library/LaunchAgents/"
echo "     launchctl load ~/Library/LaunchAgents/com.ara.wiki-sync.plist"
echo ""
echo "  2. Test the hook now:"
echo "     bash '$HOOK_PATH'"
