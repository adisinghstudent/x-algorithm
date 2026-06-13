#!/usr/bin/env bash
# wiki-staleness-check.sh — Check if the x-algorithm wiki is stale.
#
# Designed to be called by launchd (see com.ara.wiki-sync.plist).
# Sends a macOS notification and regenerates the wiki if stale.
#
# Usage: bash .ara/wiki-staleness-check.sh [--repo-root PATH] [--check-only]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && pwd)}"
CHECK_ONLY="${2:-}"

SYNC_SCRIPT="$REPO_ROOT/.ara/sync-wiki.py"

if [ ! -f "$SYNC_SCRIPT" ]; then
    echo "[wiki-staleness-check] ERROR: sync-wiki.py not found at $SYNC_SCRIPT" >&2
    exit 1
fi

if [ "$CHECK_ONLY" = "--check-only" ]; then
    python3 "$SYNC_SCRIPT" --repo-root "$REPO_ROOT" --check-only --notify
else
    python3 "$SYNC_SCRIPT" --repo-root "$REPO_ROOT" --notify --auto-commit
fi
