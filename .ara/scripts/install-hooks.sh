#!/usr/bin/env bash
# .ara/scripts/install-hooks.sh
#
# Installs (or updates) the git hooks defined in .ara/hooks/ into .git/hooks/.
# Safe to re-run: it symlinks, so the source file is always canonical.
#
# Usage:
#   bash .ara/scripts/install-hooks.sh
#
# Hooks installed:
#   post-commit  → regenerates .ara/wiki/ and amends the commit

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HOOKS_SRC="$REPO_ROOT/.ara/hooks"
HOOKS_DST="$REPO_ROOT/.git/hooks"

if [[ ! -d "$HOOKS_DST" ]]; then
    echo "ERROR: .git/hooks directory not found. Is $REPO_ROOT a git repo?" >&2
    exit 1
fi

installed=0
for src in "$HOOKS_SRC"/*; do
    name="$(basename "$src")"
    dst="$HOOKS_DST/$name"
    # Back up existing hook if it is not already our symlink
    if [[ -f "$dst" ]] && [[ ! -L "$dst" ]]; then
        mv "$dst" "${dst}.bak"
        echo "Backed up existing $name → ${name}.bak"
    fi
    ln -sf "$src" "$dst"
    chmod +x "$src"
    echo "Installed hook: $name"
    installed=$((installed + 1))
done

echo "Done. $installed hook(s) installed."
echo "Run 'bash .ara/scripts/wiki-sync.sh --commit' to do an initial sync."
