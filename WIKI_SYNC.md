# Wiki Sync Automation

This document explains how to keep `.ara/wiki/` automatically in sync with the repository as code changes.

## What's included

| File | Purpose |
|------|---------|
| `scripts/sync-wiki.py` | Full wiki regenerator — reads source, rewrites all `.ara/wiki/` docs, updates `index.json`, commits |
| `scripts/check-wiki-staleness.sh` | Lightweight staleness check — no writes, exits 1 when stale |
| `.ara/wiki/.wikignore` | Exclusion patterns (like `.gitignore`) for paths the wiki generator should skip |

## Quick start

```bash
# Check if wiki is stale
bash scripts/check-wiki-staleness.sh

# Regenerate and commit (from repo root)
python3 scripts/sync-wiki.py

# Dry run (write files but don't commit)
python3 scripts/sync-wiki.py --dry-run

# Force regeneration even if wiki is current
python3 scripts/sync-wiki.py --force
```

## Scheduling options

### Option A — git post-commit hook (recommended for local development)

Wire the sync script to run automatically after every `git commit`:

```bash
cat > .git/hooks/post-commit << 'EOF'
#!/usr/bin/env bash
python3 "$(git rev-parse --show-toplevel)/scripts/sync-wiki.py" --quiet
EOF
chmod +x .git/hooks/post-commit
```

This runs synchronously after each commit. If you want it non-blocking, add `&` at the end of the python3 line.

### Option B — launchd on macOS (runs on a schedule even when not actively developing)

Create `~/Library/LaunchAgents/so.ara.x-algorithm-wiki-sync.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>so.ara.x-algorithm-wiki-sync</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/python3</string>
        <string>/Users/adi/Code/x-algorithm/scripts/sync-wiki.py</string>
        <string>--repo-root</string>
        <string>/Users/adi/Code/x-algorithm</string>
        <string>--quiet</string>
    </array>
    <key>StartInterval</key>
    <integer>3600</integer>  <!-- every hour -->
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/x-algorithm-wiki-sync.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/x-algorithm-wiki-sync.log</string>
    <key>WorkingDirectory</key>
    <string>/Users/adi/Code/x-algorithm</string>
</dict>
</plist>
```

Load it:

```bash
launchctl load ~/Library/LaunchAgents/so.ara.x-algorithm-wiki-sync.plist
```

### Option C — cron

```cron
# Check every hour; regenerate if stale
0 * * * * cd /Users/adi/Code/x-algorithm && python3 scripts/sync-wiki.py --quiet >> /tmp/wiki-sync.log 2>&1
```

### Option D — Ara background agent (this repo)

The `check-wiki-staleness.sh` script can be wired as an Ara cron task that:
1. Runs `check-wiki-staleness.sh` on a schedule.
2. If exit code is 1 (stale), spawns a background agent that runs `sync-wiki.py` and opens a PR.

## Controlling which files are indexed

Edit `.ara/wiki/.wikignore`. The format is identical to `.gitignore`:

```
# Skip Python virtual environments
.venv/

# Skip test caches  
.pytest_cache/

# Skip generated HTML
*.html
```

The following directories are **always** excluded regardless of `.wikignore`:
`.venv`, `venv`, `node_modules`, `.pytest_cache`, `__pycache__`, `.mypy_cache`, `.ruff_cache`, `.tox`, `dist`, `build`, `.git`

## How it works

1. `sync-wiki.py` reads `.ara/wiki/index.json` and extracts the `commit` field.
2. It compares that to `git rev-parse --short HEAD`.
3. If they differ, it regenerates all wiki markdown using only stdlib Python:
   - Scans each top-level folder for source files (respecting `.wikignore`).
   - Detects the language stack from file extensions.
   - Extracts top-level function/class/impl definitions.
   - Writes `overview.md`, `repository-layout.md`, `repo-note.md`, and one `folders/<name>.md` per top-level directory.
   - Rebuilds `index.json` with the new commit hash and timestamp.
4. Commits the updated `.ara/wiki/` directory.

## Staleness notification

If the script cannot commit (e.g. detached HEAD, read-only CI environment), pass `--notify` to write `.ara/wiki/STALE`. Downstream tooling can check for this file to surface a notification.

```bash
python3 scripts/sync-wiki.py --notify
cat .ara/wiki/STALE  # if wiki was stale and commit failed
```
