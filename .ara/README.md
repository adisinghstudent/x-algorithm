# x-algorithm Wiki Auto-Sync

## Overview

This directory contains scripts that keep `.ara/wiki/` in sync with the actual source code in the x-algorithm repo.

The wiki at `.ara/wiki/index.json` records the git commit it was generated from. Whenever new commits land (or when run on a schedule), `watch_and_sync_wiki.py` detects the drift and regenerates the wiki automatically.

## Scripts

### `.ara/scripts/regenerate_wiki.py`

Regenerates the full `.ara/wiki/` from scratch based on the current repo state.

```bash
# Check if wiki is stale (exit 2 = stale, useful in CI)
python3 .ara/scripts/regenerate_wiki.py --check

# Regenerate if stale
python3 .ara/scripts/regenerate_wiki.py

# Force regenerate even if up-to-date
python3 .ara/scripts/regenerate_wiki.py --force

# Preview what would change without writing
python3 .ara/scripts/regenerate_wiki.py --dry-run
```

### `.ara/scripts/watch_and_sync_wiki.py`

Detects drift between HEAD and the wiki's stamped commit, regenerates, and optionally commits the result. Designed to run as a scheduled Ara task or launchd job.

```bash
# Run the watcher (regenerates and commits if stale)
python3 .ara/scripts/watch_and_sync_wiki.py

# Dry run (no writes, no commits)
python3 .ara/scripts/watch_and_sync_wiki.py --dry-run
```

**Environment variables:**

| Variable | Default | Purpose |
|---|---|---|
| `WIKI_NOTIFY_AFTER_HOURS` | `48` | Emit a warning if wiki is older than N hours |
| `WIKI_GIT_AUTHOR_NAME` | `Ara Wiki Bot` | Git commit author name |
| `WIKI_GIT_AUTHOR_EMAIL` | `ara@ara.so` | Git commit author email |
| `WIKI_DRY_RUN` | `0` | Set to `1` to skip all writes |
| `WIKI_AUTO_COMMIT` | `1` | Set to `0` to regenerate but not commit |

## Scheduling with Ara

To run the watcher on a daily schedule, create an Ara scheduled task:

```
python3 /path/to/x-algorithm/.ara/scripts/watch_and_sync_wiki.py
```

Ara's cron runner captures the structured output (lines prefixed with `ℹ️`, `⚠️`, `❌`) and surfaces warnings in the notification panel.

## Scheduling with launchd (manual)

Create `~/Library/LaunchAgents/so.ara.x-algorithm-wiki-sync.plist` with:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>so.ara.x-algorithm-wiki-sync</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/python3</string>
        <string>/Users/adi/Code/x-algorithm/.ara/scripts/watch_and_sync_wiki.py</string>
    </array>
    <key>StartInterval</key>
    <integer>86400</integer>
    <key>StandardOutPath</key>
    <string>/tmp/x-algorithm-wiki-sync.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/x-algorithm-wiki-sync.err</string>
</dict>
</plist>
```

Load with: `launchctl load ~/Library/LaunchAgents/so.ara.x-algorithm-wiki-sync.plist`

## How staleness is detected

1. `index.json` records the `commit` field — the short SHA the wiki was last generated from.
2. The watcher runs `git diff --name-only <wiki_commit> HEAD` to find changed files.
3. Only files with source extensions (`.py`, `.rs`, `.ts`, `.md`, `.toml`, etc.) count — wiki files themselves are ignored.
4. If any source files changed, the wiki is regenerated.
5. After 48 hours of staleness, a `⚠️` warning is emitted regardless.
