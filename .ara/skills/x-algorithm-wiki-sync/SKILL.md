---
name: x-algorithm-wiki-sync
description: >
  Monitors x-algorithm repo for source code changes and regenerates the .ara/wiki/
  documentation automatically. Use when the wiki commit in .ara/wiki/index.json
  lags behind HEAD, or to set up/run the scheduled sync automation.
tags:
  - x-algorithm
  - wiki
  - automation
  - cron
---

# x-algorithm Wiki Auto-Sync Skill

## When to use

- You notice `.ara/wiki/index.json` has a `commit` field that doesn't match `git rev-parse --short HEAD`
- You want to regenerate the wiki after a batch of source changes
- You want to schedule or run the recurring sync automation

## Key scripts (relative to repo root)

- `.ara/scripts/regenerate_wiki.py` — one-shot wiki regeneration
- `.ara/scripts/watch_and_sync_wiki.py` — watcher: detects drift, regenerates, commits

## Quick start

```bash
# 1. Check if wiki is stale
python3 .ara/scripts/regenerate_wiki.py --check
# Exit code 0 = current, exit code 2 = stale

# 2. Regenerate (only if stale)
python3 .ara/scripts/regenerate_wiki.py

# 3. Force regenerate
python3 .ara/scripts/regenerate_wiki.py --force

# 4. Run full sync automation (detects staleness, regenerates, commits)
python3 .ara/scripts/watch_and_sync_wiki.py

# 5. Dry run the sync automation
python3 .ara/scripts/watch_and_sync_wiki.py --dry-run
```

## Staleness detection

The watcher compares `index.json["commit"]` against `git rev-parse --short HEAD`.
If they differ, it runs `git diff --name-only <wiki_commit> HEAD` and checks for
source file changes (`.py`, `.rs`, `.ts`, `.md`, `.toml`, etc.).
If any source file changed, the wiki is regenerated.

## Scheduling

Set up as a daily Ara scheduled task or launchd job. See `.ara/README.md` in the
x-algorithm repo for launchd plist template.

## Pitfalls

- Run scripts with `--repo-root /path/to/x-algorithm` if not running from inside the repo
- The watcher commits staged `.ara/wiki/` changes using the `GIT_AUTHOR_*` env vars
  (defaults to "Ara Wiki Bot <ara@ara.so>")
- `WIKI_AUTO_COMMIT=0` regenerates but does not commit — useful when you want to review diff first
- Script requires Python 3.9+ (uses `from __future__ import annotations`)
