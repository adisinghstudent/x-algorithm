#!/usr/bin/env bash
# check-wiki-staleness.sh — Lightweight staleness check for cron/launchd.
#
# Usage:
#   ./scripts/check-wiki-staleness.sh [REPO_ROOT]
#
# Exit codes:
#   0  wiki is current
#   1  wiki is stale (prints a human-readable message to stdout)
#   2  error (git unavailable, wiki missing, etc.)
#
# This script is intentionally minimal: it only reads index.json and calls
# `git rev-parse --short HEAD`.  It does not modify any files.
# Pipe its output into whatever notification system you prefer.
#
# Example crontab (check every hour, log to ~/wiki-check.log):
#   0 * * * * cd /Users/adi/Code/x-algorithm && bash scripts/check-wiki-staleness.sh >> ~/wiki-check.log 2>&1
#
# Example launchd plist: see WIKI_SYNC.md for the full plist template.

set -euo pipefail

REPO_ROOT="${1:-$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel 2>/dev/null || pwd)}"
WIKI_INDEX="$REPO_ROOT/.ara/wiki/index.json"
STALE_MARKER="$REPO_ROOT/.ara/wiki/STALE"
TIMESTAMP="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

# --- Sanity checks ---
if ! command -v git >/dev/null 2>&1; then
    echo "[$TIMESTAMP] ERROR: git not found in PATH" >&2
    exit 2
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "[$TIMESTAMP] ERROR: python3 not found in PATH" >&2
    exit 2
fi

if [ ! -f "$WIKI_INDEX" ]; then
    echo "[$TIMESTAMP] STALE: .ara/wiki/index.json not found at $WIKI_INDEX"
    exit 1
fi

# --- Extract wiki commit from index.json ---
WIKI_COMMIT="$(python3 -c "
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
print(d.get('commit', ''))
" "$WIKI_INDEX" 2>/dev/null || echo "")"

# --- Get repo HEAD ---
HEAD_COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo "")"

if [ -z "$HEAD_COMMIT" ]; then
    echo "[$TIMESTAMP] ERROR: could not determine git HEAD in $REPO_ROOT" >&2
    exit 2
fi

# --- Compare ---
if [ "$WIKI_COMMIT" = "$HEAD_COMMIT" ]; then
    echo "[$TIMESTAMP] OK: wiki is current (commit $HEAD_COMMIT)"
    # Remove stale marker if present
    rm -f "$STALE_MARKER"
    exit 0
else
    GENERATED_AT="$(python3 -c "
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
print(d.get('generatedAt', 'unknown'))
" "$WIKI_INDEX" 2>/dev/null || echo "unknown")"

    echo "[$TIMESTAMP] STALE: wiki at commit $WIKI_COMMIT (generated $GENERATED_AT), HEAD is $HEAD_COMMIT"
    echo "[$TIMESTAMP] Run: python3 $REPO_ROOT/scripts/sync-wiki.py to update"
    exit 1
fi
