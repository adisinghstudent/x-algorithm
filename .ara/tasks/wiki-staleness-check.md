# .ara/tasks/wiki-staleness-check.md
#
# Ara scheduled task: x-algorithm wiki staleness check
# =====================================================
#
# Schedule: run daily (or manually via `hermes task run wiki-staleness-check`)
#
# What it does
# ------------
# 1. Checks whether .ara/wiki/index.json is behind HEAD.
# 2. If stale, regenerates the wiki and commits the result.
# 3. Notifies you with a summary message.
#
# How to register this as an Ara cron job
# ----------------------------------------
# In Hermes / Ara, create a cron that runs daily and executes:
#
#   bash /Users/adi/Code/x-algorithm/.ara/scripts/wiki-sync.sh --notify --commit
#
# Or trigger manually:
#
#   cd /Users/adi/Code/x-algorithm
#   bash .ara/scripts/wiki-sync.sh --notify --commit
#
# ---
# cron: 0 9 * * *
# command: bash /Users/adi/Code/x-algorithm/.ara/scripts/wiki-sync.sh --notify --commit
# working_directory: /Users/adi/Code/x-algorithm
# notify_on_complete: true
# ---

## Task Description

Keep the `.ara/wiki/` documentation in sync with the x-algorithm codebase.

The wiki is generated from source files across five subsystems:
`candidate-pipeline/`, `grox/`, `home-mixer/`, `phoenix/`, and `thunder/`.

When code changes are committed, the wiki's `index.json` records the commit
hash it was generated from. This task detects when that hash differs from
`HEAD` and regenerates the wiki automatically.

## Staleness Detection

A simple git-based check:

```
wiki_commit  = jq -r .commit .ara/wiki/index.json
head_commit  = git rev-parse --short HEAD
stale        = (wiki_commit != head_commit)
```

The `sync_wiki.py` script does this check internally and exits 1 when stale
(useful in CI: `python .ara/scripts/sync_wiki.py --check-only`).

## Manual Operations

| Goal | Command |
|------|---------|
| Check if stale | `bash .ara/scripts/wiki-sync.sh --check-only` |
| Regenerate (no commit) | `bash .ara/scripts/wiki-sync.sh` |
| Regenerate + commit | `bash .ara/scripts/wiki-sync.sh --commit` |
| Full notify + commit | `bash .ara/scripts/wiki-sync.sh --notify --commit` |

## Hook-based Auto-sync

After cloning or pulling, run once to install the post-commit hook:

```bash
bash .ara/scripts/install-hooks.sh
```

After that, every commit automatically amends itself to include fresh wiki
pages in `.ara/wiki/` — no separate wiki commit ever needed.

## CI Integration

Add to your CI pipeline (e.g. GitHub Actions) to block merges when wiki is stale:

```yaml
- name: Check wiki freshness
  run: python .ara/scripts/sync_wiki.py --check-only
```

Or regenerate-and-push in CI:

```yaml
- name: Sync wiki
  run: |
    bash .ara/scripts/wiki-sync.sh --commit
    git push
```
