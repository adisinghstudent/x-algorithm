# Wiki Sync Automation

These scripts keep `.ara/wiki/` in sync with the x-algorithm source code automatically.

## The problem they solve

The Ara wiki index tracks which git commit it was generated from. When code changes land but the wiki is not regenerated, documentation drifts from reality. `update_wiki.py` detects this drift and rebuilds the wiki.

## Scripts

### `scripts/update_wiki.py`

The core sync script. Compares the commit recorded in `.ara/wiki/index.json` against the current `HEAD`. If they differ (and the diff touches code or docs files), it regenerates all wiki markdown pages and updates `index.json`.

```
python3 scripts/update_wiki.py [--force] [--notify] [--dry-run] [--repo-path PATH]
```

Flags:
- `--force` — regenerate even if the commit hash matches
- `--notify` — send a macOS notification after regenerating (or if stale in dry-run mode)
- `--dry-run` — print what would change, exit 2 if stale, don't write any files
- `--repo-path PATH` — override the repo root (default: two directories above the script)

Exit codes: 0 = up to date or regenerated OK, 1 = error, 2 = stale + dry-run.

### `scripts/watch_wiki.sh`

Shell wrapper around `update_wiki.py`. After regeneration it runs `git add .ara/wiki/ && git commit` to persist the updated wiki. Suitable for use in cron or launchd.

```
bash scripts/watch_wiki.sh [--force] [--no-commit] [--no-notify]
```

Logs to `.ara/wiki-sync.log` inside the repo.

### `scripts/so.ara.wiki-sync.x-algorithm.plist`

macOS launchd user agent that runs `watch_wiki.sh` every hour.

**Install:**
```
cp scripts/so.ara.wiki-sync.x-algorithm.plist \
   ~/Library/LaunchAgents/so.ara.wiki-sync.x-algorithm.plist
launchctl load ~/Library/LaunchAgents/so.ara.wiki-sync.x-algorithm.plist
```

**Check status:**
```
launchctl list | grep ara.wiki
tail -f /tmp/ara-wiki-sync-x-algorithm.log
```

**Uninstall:**
```
launchctl unload ~/Library/LaunchAgents/so.ara.wiki-sync.x-algorithm.plist
rm ~/Library/LaunchAgents/so.ara.wiki-sync.x-algorithm.plist
```

## Cron alternative

If you prefer cron over launchd, add this to your crontab (`crontab -e`):

```
0 * * * * /bin/bash /Users/adi/Code/x-algorithm/scripts/watch_wiki.sh >> /tmp/ara-wiki-sync.log 2>&1
```

## How it works

1. Reads `.ara/wiki/index.json` to find the commit the wiki was last built from.
2. Runs `git rev-parse --short HEAD` to get the current commit.
3. If they differ, runs `git diff --name-only <old> HEAD` to see what changed.
4. Filters the changed file list to code/docs extensions (`.py`, `.rs`, `.ts`, `.md`, `.toml`, etc.). Non-code-only changes (lock files, binaries) are skipped.
5. Rebuilds all wiki markdown pages by reading source files directly from disk.
6. Writes updated `index.json` with the new commit hash and timestamp.
7. `watch_wiki.sh` then commits the result with message `wiki: auto-sync with commit <sha>`.

## What gets regenerated

- `.ara/wiki/repo-note.md` — raw README content
- `.ara/wiki/overview.md` — top-level directory listing, commit pointer
- `.ara/wiki/repository-layout.md` — per-folder stack and key file summary
- `.ara/wiki/folders/<name>.md` — per-folder guide with key definitions, important files
- `.ara/wiki/index.json` — document manifest with source line ranges
