# Wiki Sync System

This directory contains the tooling that keeps `.ara/wiki/` automatically in sync with the x-algorithm codebase.

## The problem it solves

The wiki's `index.json` was generated at commit `2d2d87b` (2026-06-05) while code kept moving — creating silent documentation drift. These scripts close that gap by regenerating the wiki on every commit and checking freshness on a daily schedule.

## Files

| File | Purpose |
|------|---------|
| `sync-wiki.py` | Core wiki generator — walks the repo, extracts definitions, writes `index.json` + per-page markdown |
| `install-wiki-hook.sh` | One-time installer that adds a `git post-commit` hook so the wiki updates on every commit |
| `wiki-staleness-check.sh` | Thin wrapper called by launchd; checks staleness and notifies if needed |
| `com.ara.wiki-sync.plist` | launchd plist — runs the check daily at 09:00 and sends a macOS notification |

## Quick start

### 1. Install the git hook (updates wiki on every commit)

```bash
bash .ara/install-wiki-hook.sh
```

This appends a background call to `sync-wiki.py --auto-commit` to `.git/hooks/post-commit`. The wiki update runs asynchronously so commits feel instant.

### 2. Install the daily launchd job (catches drift from non-local changes)

```bash
cp .ara/com.ara.wiki-sync.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.ara.wiki-sync.plist
```

This fires every morning at 09:00 and sends a macOS notification if the wiki is behind.

### 3. Run manually at any time

```bash
# Check staleness only:
python3 .ara/sync-wiki.py --check-only

# Regenerate now:
python3 .ara/sync-wiki.py

# Regenerate and auto-commit:
python3 .ara/sync-wiki.py --auto-commit

# Force regenerate even if commit matches:
python3 .ara/sync-wiki.py --force --auto-commit
```

## How sync-wiki.py works

1. **Reads HEAD commit** from `git rev-parse --short HEAD`.
2. **Compares** against the `commit` field in `.ara/wiki/index.json`.
3. If they differ, **walks all source files** (`.py`, `.rs`, `.ts`, `.go`, …) skipping `target/`, `node_modules/`, etc.
4. **Extracts key definitions** (top-level `class`, `fn`, `pub struct`, `export function`, …) from each file.
5. **Generates** one markdown page per top-level folder plus overview, layout, and repo-note pages.
6. **Writes** `index.json` (the format Ara's wiki UI reads) and the markdown files.
7. Optionally **commits** the result with message `docs(wiki): regenerate from latest codebase structure`.
8. Optionally **notifies** via macOS `osascript`.

## Uninstalling

```bash
# Remove the launchd job:
launchctl unload ~/Library/LaunchAgents/com.ara.wiki-sync.plist
rm ~/Library/LaunchAgents/com.ara.wiki-sync.plist

# Remove the post-commit hook lines:
# Edit .git/hooks/post-commit and delete the "ara wiki sync" block.
```
