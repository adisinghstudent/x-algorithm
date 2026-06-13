#!/usr/bin/env bash
# .ara/scripts/wiki-sync.sh
#
# Thin shell wrapper around sync_wiki.py.
# Designed to be called by:
#   - the git post-commit hook  (.ara/hooks/post-commit → install via install-hooks.sh)
#   - the Hermes cron task      (.ara/tasks/wiki-staleness-check.md)
#   - manual invocation
#
# Usage:
#   wiki-sync.sh [--commit] [--check-only] [--notify]
#
# All flags are forwarded to sync_wiki.py.
#
# The script resolves REPO_ROOT automatically: it walks up from its own
# location (.ara/scripts/) two levels to the repository root, so it works
# regardless of cwd.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Prefer the repo's own python (uv-managed) if phoenix has one, else system python3
PYTHON="${REPO_ROOT}/phoenix/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="$(command -v python3 2>/dev/null || true)"
fi
if [[ -z "$PYTHON" ]]; then
    echo "ERROR: python3 not found. Cannot run wiki sync." >&2
    exit 1
fi

exec "$PYTHON" "$SCRIPT_DIR/sync_wiki.py" --repo "$REPO_ROOT" "$@"
