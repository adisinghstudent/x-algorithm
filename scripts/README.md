# scripts/

This directory contains the wiki-sync automation for the x-algorithm repo.

## Files

- `update_wiki.py` — detection and regeneration script. Reads `.ara/wiki/index.json`
  to find the recorded commit, diffs it against `HEAD`, and regenerates all wiki pages
  (overview, per-folder guides, `index.json`) when significant code changes are detected.

- `watch_wiki.sh` — shell wrapper. Calls `update_wiki.py`, then stages and commits any
  changed wiki files with a standardised message. Designed to be run by launchd or manually.

- `so.ara.wiki-sync.x-algorithm.plist` — macOS launchd user agent. Runs `watch_wiki.sh`
  hourly and at login.

## Installation (one-time)

```bash
chmod +x scripts/watch_wiki.sh

# Copy the plist to your LaunchAgents directory
cp scripts/so.ara.wiki-sync.x-algorithm.plist ~/Library/LaunchAgents/

# Load the agent (starts immediately and re-runs hourly)
launchctl load ~/Library/LaunchAgents/so.ara.wiki-sync.x-algorithm.plist
```

## Verification

```bash
# Check that the agent is registered
launchctl list | grep ara.wiki

# Tail the log
tail -f /tmp/ara-wiki-sync-x-algorithm.log
```

## Manual run

```bash
# Regenerate wiki and commit if changed
bash scripts/watch_wiki.sh --notify

# Detect staleness without writing anything
python3 scripts/update_wiki.py --dry-run --notify
```

## How it works

1. `update_wiki.py` reads `.ara/wiki/index.json` to find `commit` (the SHA when the wiki
   was last generated).
2. It compares that to `git rev-parse --short HEAD`.
3. If the SHAs differ, it checks `git diff --name-only <old> HEAD` for significant file
   changes (`.py`, `.rs`, `.ts`, `.md`, `.json`, `.toml` — excluding venv packages).
4. If significant changes are found, it regenerates:
   - `overview.md` — from the top 60 lines of `README.md`
   - `repository-layout.md` — top-level folder structure
   - `repo-note.md` — landing note with sync timestamp
   - `folders/<name>.md` — per-folder guide for each of the five top-level components
   - `index.json` — updated with the new commit SHA and document list
5. `watch_wiki.sh` then commits the changed `.ara/wiki/` files.

## Exit codes (update_wiki.py)

| Code | Meaning |
|------|---------|
| 0    | Already up to date, or regenerated successfully |
| 1    | Error (git unavailable, wiki dir missing) |
| 2    | Stale detected in `--dry-run` mode — update needed but skipped |
