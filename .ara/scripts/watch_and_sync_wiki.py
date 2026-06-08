#!/usr/bin/env python3
"""
.ara/scripts/watch_and_sync_wiki.py

Scheduled Ara automation: watches x-algorithm for new commits,
regenerates .ara/wiki/ when source files change, commits the update,
and prints a notification if the wiki was stale for too long.

Designed to run as a periodic Ara cron task or launchd job.

Usage:
    python3 .ara/scripts/watch_and_sync_wiki.py [--repo-root PATH]

Environment variables (all optional):
    WIKI_NOTIFY_AFTER_HOURS   — emit a stale warning after N hours (default 48)
    WIKI_GIT_AUTHOR_NAME      — git commit author name (default "Ara Wiki Bot")
    WIKI_GIT_AUTHOR_EMAIL     — git commit author email (default "ara@ara.so")
    WIKI_DRY_RUN              — set to "1" to skip writing and committing
    WIKI_AUTO_COMMIT          — set to "0" to regenerate but not commit (default "1")
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
WIKI_DIR = REPO_ROOT / ".ara" / "wiki"
REGENERATE_SCRIPT = SCRIPT_DIR / "regenerate_wiki.py"

# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------

NOTIFY_AFTER_HOURS = int(os.environ.get("WIKI_NOTIFY_AFTER_HOURS", "48"))
GIT_AUTHOR_NAME = os.environ.get("WIKI_GIT_AUTHOR_NAME", "Ara Wiki Bot")
GIT_AUTHOR_EMAIL = os.environ.get("WIKI_GIT_AUTHOR_EMAIL", "ara@ara.so")
DRY_RUN = os.environ.get("WIKI_DRY_RUN", "0") == "1"
AUTO_COMMIT = os.environ.get("WIKI_AUTO_COMMIT", "1") == "1"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def git(cmd: list[str], cwd: Path = REPO_ROOT, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_AUTHOR_NAME": GIT_AUTHOR_NAME, "GIT_AUTHOR_EMAIL": GIT_AUTHOR_EMAIL,
           "GIT_COMMITTER_NAME": GIT_AUTHOR_NAME, "GIT_COMMITTER_EMAIL": GIT_AUTHOR_EMAIL}
    return subprocess.run(["git"] + cmd, cwd=cwd, capture_output=True, text=True, env=env,
                          check=check)


def current_head() -> str:
    r = git(["rev-parse", "--short", "HEAD"])
    return r.stdout.strip()


def wiki_commit() -> str:
    index_path = WIKI_DIR / "index.json"
    if not index_path.exists():
        return "(none)"
    try:
        with index_path.open() as f:
            return json.load(f).get("commit", "(unknown)")
    except (json.JSONDecodeError, OSError):
        return "(parse error)"


def wiki_age_hours() -> float | None:
    """Hours since the wiki was last generated. None if unknown."""
    index_path = WIKI_DIR / "index.json"
    if not index_path.exists():
        return None
    try:
        with index_path.open() as f:
            d = json.load(f)
        ts = d.get("generatedAt")
        if not ts:
            return None
        generated = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        return (now - generated).total_seconds() / 3600
    except (json.JSONDecodeError, ValueError, OSError):
        return None


def has_uncommitted_wiki_changes() -> bool:
    r = git(["status", "--porcelain", ".ara/wiki/"], check=False)
    return bool(r.stdout.strip())


def files_changed_since(commit: str) -> list[str]:
    """Files changed between `commit` and HEAD."""
    if commit in ("(none)", "(unknown)", "(parse error)"):
        return ["<unknown — wiki has never been generated>"]
    try:
        r = git(["diff", "--name-only", commit, "HEAD"], check=False)
        return [l for l in r.stdout.splitlines() if l]
    except Exception:
        return []


def run_regenerate(dry_run: bool = False) -> int:
    """Run regenerate_wiki.py. Returns its exit code."""
    cmd = [sys.executable, str(REGENERATE_SCRIPT), "--force"]
    if dry_run:
        cmd.append("--dry-run")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    return result.returncode


def commit_wiki_update(head: str) -> bool:
    """
    Stage all .ara/wiki/ changes and commit. Returns True if a commit was made.
    """
    if not has_uncommitted_wiki_changes():
        return False

    r_add = git(["add", ".ara/wiki/"], check=False)
    if r_add.returncode != 0:
        print(f"[watch] git add failed: {r_add.stderr.strip()}", file=sys.stderr)
        return False

    # Check if there's actually something staged
    r_diff = git(["diff", "--cached", "--stat"], check=False)
    if not r_diff.stdout.strip():
        return False

    msg = f"wiki: regenerate .ara/wiki/ for commit {head}\n\nAutomated update by .ara/scripts/watch_and_sync_wiki.py"
    r_commit = git(["commit", "--message", msg], check=False)
    if r_commit.returncode != 0:
        print(f"[watch] git commit failed: {r_commit.stderr.strip()}", file=sys.stderr)
        return False

    print(f"[watch] Committed wiki update for {head}")
    return True


def emit_notification(msg: str, level: str = "info") -> None:
    """
    Print a notification. In a real Ara cron context this surfaces
    in the Ara notification panel. For now we emit structured output
    that Ara's cron runner can capture.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tag = {"info": "ℹ️", "warn": "⚠️", "error": "❌"}.get(level, "ℹ️")
    print(f"{tag} [{ts}] {msg}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    global REPO_ROOT, WIKI_DIR, DRY_RUN  # must be declared before any use of these names

    parser = argparse.ArgumentParser(description="Watch x-algorithm and sync wiki on changes")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.repo_root and args.repo_root != REPO_ROOT:
        REPO_ROOT = args.repo_root.resolve()
        WIKI_DIR = REPO_ROOT / ".ara" / "wiki"
    if args.dry_run:
        DRY_RUN = True

    head = current_head()
    w_commit = wiki_commit()
    age = wiki_age_hours()

    emit_notification(f"Checking wiki: HEAD={head}, wiki={w_commit}")

    # Check for staleness
    changed = files_changed_since(w_commit)
    source_changed = [
        f for f in changed
        if Path(f).suffix in {".py", ".rs", ".ts", ".tsx", ".md", ".toml", ".json", ".yaml"}
        and not f.startswith(".ara/")
    ]

    is_stale = bool(source_changed) or w_commit not in (head, "(none)")

    if not is_stale:
        emit_notification(f"Wiki is current at {head}. Nothing to do.")
        return 0

    # Report what changed
    if source_changed:
        emit_notification(
            f"Source files changed since wiki was generated ({w_commit}):\n  "
            + "\n  ".join(source_changed[:10])
            + (" …and more" if len(source_changed) > 10 else "")
        )

    # Age-based staleness notification
    if age is not None and age > NOTIFY_AFTER_HOURS:
        emit_notification(
            f"Wiki has been stale for {age:.1f} hours (threshold: {NOTIFY_AFTER_HOURS}h). "
            f"Current HEAD is {head}, wiki is at {w_commit}.",
            level="warn",
        )
    elif age is None:
        emit_notification("Wiki has never been generated.", level="warn")

    # Regenerate
    emit_notification(f"Regenerating wiki for HEAD {head}...")
    rc = run_regenerate(dry_run=DRY_RUN)
    if rc != 0:
        emit_notification(f"Wiki regeneration failed (exit code {rc})", level="error")
        return 1

    if DRY_RUN:
        emit_notification("[dry-run] Skipped commit step.")
        return 0

    # Commit if AUTO_COMMIT
    if AUTO_COMMIT:
        committed = commit_wiki_update(head)
        if committed:
            emit_notification(f"Wiki committed for {head}.")
        else:
            emit_notification("Wiki regenerated but no changes to commit (already up-to-date).")
    else:
        emit_notification("Wiki regenerated. AUTO_COMMIT is off — commit manually.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
