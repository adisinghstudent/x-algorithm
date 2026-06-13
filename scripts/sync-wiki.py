#!/usr/bin/env python3
"""
sync-wiki.py — Keep .ara/wiki/ in sync with the repository HEAD.

Usage:
    python3 scripts/sync-wiki.py [--repo-root PATH] [--dry-run] [--force]

What it does:
1. Reads the commit hash recorded in .ara/wiki/index.json.
2. Compares it to the current HEAD of the repository.
3. If they differ (wiki is stale):
   a. Re-generates every markdown document in .ara/wiki/ from the current
      source files (overview, repository-layout, per-folder guides).
   b. Updates index.json with the new commit hash and timestamp.
   c. Commits all changes under .ara/wiki/ with a descriptive message.
4. If they match (wiki is current), exits 0 with a status line.
5. If regeneration would be a no-op (nothing really changed), skips the commit.

Staleness notification:
    If --notify is passed and the wiki is stale but cannot be regenerated
    (e.g. running in a CI environment without git write access), the script
    writes .ara/wiki/STALE to signal to downstream tooling that the wiki
    needs manual attention.

The script is intentionally self-contained with only stdlib so it can run
in any Python 3.8+ environment without installing dependencies.

Scheduling:
    Run via launchd, cron, or a git post-commit hook.  See WIKI_SYNC.md for
    wiring instructions.

Exclusion patterns:
    Create .ara/wiki/.wikignore with one glob pattern per line to prevent
    certain source paths from being indexed.  Blank lines and lines starting
    with '#' are ignored.  Patterns are matched against paths relative to the
    repo root.  Example entries:
        phoenix/.venv/
        **/.pytest_cache/
        **/node_modules/
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIKI_DIR_NAME = ".ara/wiki"
INDEX_FILE = "index.json"
STALE_MARKER = "STALE"
WIKIGNORE_FILE = ".wikignore"

# Folders the wiki generator always treats as noise (virtual-env style dirs).
DEFAULT_EXCLUDED_DIRS = {
    ".venv", "venv", "env", ".env",
    "node_modules", ".pytest_cache", "__pycache__",
    ".mypy_cache", ".ruff_cache", ".tox", "dist", "build",
    ".git",
}

# Source-file extensions we care about for "Key Definitions" extraction.
CODE_EXTENSIONS = {".py", ".rs", ".ts", ".tsx", ".js", ".go", ".java", ".kt", ".swift", ".cpp", ".c", ".h"}

MAX_DEFINITION_LINES = 8   # how many def/fn/fn/impl lines to show per file
MAX_FILES_PER_FOLDER = 5   # max representative files in the layout doc


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

def git(args: list[str], cwd: Path) -> str:
    """Run a git command and return stdout (stripped). Raises on error."""
    result = subprocess.run(
        ["git"] + args, cwd=cwd, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def head_commit(repo_root: Path) -> str:
    return git(["rev-parse", "--short", "HEAD"], cwd=repo_root)


def head_commit_date(repo_root: Path) -> str:
    """ISO 8601 date of the HEAD commit."""
    ts = git(["log", "-1", "--format=%cI"], cwd=repo_root)
    return ts


def has_uncommitted_changes(repo_root: Path, path: Path) -> bool:
    out = git(["status", "--porcelain", str(path.relative_to(repo_root))], cwd=repo_root)
    return bool(out.strip())


def commit_wiki(repo_root: Path, wiki_dir: Path, commit_hash: str) -> str:
    rel = str(wiki_dir.relative_to(repo_root))
    git(["add", rel], cwd=repo_root)
    # Check if there is actually anything staged
    staged = git(["diff", "--cached", "--name-only"], cwd=repo_root)
    if not staged.strip():
        return "nothing-to-commit"
    msg = f"docs(wiki): regenerate from commit {commit_hash}\n\nAuto-updated by scripts/sync-wiki.py"
    git(["commit", "-m", msg], cwd=repo_root)
    return git(["rev-parse", "--short", "HEAD"], cwd=repo_root)


# ---------------------------------------------------------------------------
# .wikignore
# ---------------------------------------------------------------------------

def load_wikignore(wiki_dir: Path) -> list[str]:
    wf = wiki_dir / WIKIGNORE_FILE
    if not wf.exists():
        return []
    lines = wf.read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]


def is_excluded(rel_path: str, patterns: list[str]) -> bool:
    """Return True if rel_path matches any wikignore pattern or default exclude."""
    parts = Path(rel_path).parts
    # Default dir exclusions: any path component matching an excluded dir name
    for part in parts:
        if part in DEFAULT_EXCLUDED_DIRS:
            return True
    # wikignore glob patterns
    for pattern in patterns:
        # Support both file and directory patterns
        if fnmatch.fnmatch(rel_path, pattern):
            return True
        if fnmatch.fnmatch(rel_path, pattern.rstrip("/") + "/*"):
            return True
        # Match any sub-path component
        for part in parts:
            if fnmatch.fnmatch(part, pattern.rstrip("/")):
                return True
    return False


# ---------------------------------------------------------------------------
# Source-file introspection
# ---------------------------------------------------------------------------

def detect_stack(paths: list[Path]) -> str:
    exts: dict[str, int] = {}
    lang_map = {
        ".py": "Python", ".rs": "Rust", ".ts": "TypeScript",
        ".tsx": "TypeScript", ".js": "JavaScript", ".go": "Go",
        ".java": "Java", ".kt": "Kotlin", ".swift": "Swift",
        ".cpp": "C++", ".c": "C", ".h": "C/C++",
    }
    for p in paths:
        ext = p.suffix.lower()
        lang = lang_map.get(ext)
        if lang:
            exts[lang] = exts.get(lang, 0) + 1
    if not exts:
        return "Unknown"
    return ", ".join(sorted(exts, key=lambda k: -exts[k]))


def extract_definitions(path: Path, max_lines: int = MAX_DEFINITION_LINES) -> list[str]:
    """Extract top-level function/class/impl/fn definitions from a source file."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return []
    patterns_by_ext = {
        ".py": re.compile(r"^(def |class |async def )", re.MULTILINE),
        ".rs": re.compile(r"^(pub fn |fn |pub struct |struct |impl |pub enum |enum )", re.MULTILINE),
        ".ts": re.compile(r"^(export function |export class |export interface |function |class )", re.MULTILINE),
        ".tsx": re.compile(r"^(export function |export class |export interface |function |class )", re.MULTILINE),
        ".js": re.compile(r"^(export function |function |class )", re.MULTILINE),
        ".go": re.compile(r"^(func |type )", re.MULTILINE),
    }
    pattern = patterns_by_ext.get(path.suffix.lower())
    if not pattern:
        return []
    defs = []
    for m in pattern.finditer(text):
        # grab the line
        start = text.rfind("\n", 0, m.start()) + 1
        end = text.find("\n", m.start())
        if end == -1:
            end = len(text)
        line = text[start:end].strip()
        if line and len(line) < 120:
            defs.append(line)
        if len(defs) >= max_lines:
            break
    return defs


# ---------------------------------------------------------------------------
# Wiki document generators
# ---------------------------------------------------------------------------

def collect_folder_files(
    folder: Path,
    repo_root: Path,
    wikignore_patterns: list[str],
    max_depth: int = 4,
) -> list[Path]:
    """Return source files inside folder, excluding noise paths."""
    results: list[Path] = []
    for root, dirs, files in os.walk(folder):
        root_path = Path(root)
        depth = len(root_path.relative_to(folder).parts)
        if depth >= max_depth:
            dirs.clear()
            continue
        # Prune excluded dirs in-place
        dirs[:] = [
            d for d in dirs
            if not is_excluded(
                str((root_path / d).relative_to(repo_root)), wikignore_patterns
            )
        ]
        for f in sorted(files):
            fp = root_path / f
            rel = str(fp.relative_to(repo_root))
            if not is_excluded(rel, wikignore_patterns):
                results.append(fp)
    return sorted(results)


def make_sources_for_index(files: list[Path], repo_root: Path) -> list[dict]:
    sources = []
    for f in files[:30]:  # cap to keep index.json sane
        rel = str(f.relative_to(repo_root))
        try:
            line_count = len(f.read_text(errors="replace").splitlines())
        except OSError:
            line_count = 0
        sources.append({
            "lineEnd": min(line_count, 180),
            "lineStart": 1,
            "path": rel,
        })
    return sources


def generate_overview(repo_root: Path, wikignore_patterns: list[str], commit: str) -> str:
    """Generate overview.md content."""
    top_dirs = sorted(
        p for p in repo_root.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and not is_excluded(p.name, wikignore_patterns)
    )
    top_files = sorted(
        p for p in repo_root.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    dir_lines = "\n".join(f"- `{d.name}/`" for d in top_dirs)
    file_lines = "\n".join(f"- `{f.name}`" for f in top_files)

    readme = repo_root / "README.md"
    project_name = repo_root.name

    return f"""# {project_name}: Project Overview

## Purpose

`{project_name}` is documented from the top-level project sources below. The wiki keeps those sources attached so follow-up questions stay grounded in current files.

## Top-Level Structure

Directories:
{dir_lines}

Top-level files:
{file_lines}

## Generated Wiki Shape

The wiki is organized as a repo note, a project overview, repository layout, and one page per major folder. Each page keeps a source list so the UI can show relevant source files before the markdown body.

Last regenerated from commit `{commit}`.

## Sources

- `README.md#1-180`
"""


def generate_layout(repo_root: Path, wikignore_patterns: list[str], commit: str) -> str:
    """Generate repository-layout.md content."""
    project_name = repo_root.name
    top_dirs = sorted(
        p for p in repo_root.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and not is_excluded(p.name, wikignore_patterns)
    )

    sections = []
    for folder in top_dirs:
        files = collect_folder_files(folder, repo_root, wikignore_patterns)
        stack = detect_stack(files)
        rep_files = [str(f.relative_to(repo_root)) for f in files[:MAX_FILES_PER_FOLDER]]
        file_lines = "\n".join(f"  - `{p}`" for p in rep_files)
        sections.append(f"### `{folder.name}/`\nStack: {stack}\n{file_lines}")

    body = "\n\n".join(sections)
    return f"""# Repository Layout and Subprojects

This repo contains {len(top_dirs)} major subsystems that together implement the {project_name} system.

{body}

Wiki regenerated from commit `{commit}`.
"""


def generate_folder_guide(
    folder: Path, repo_root: Path, wikignore_patterns: list[str], commit: str
) -> str:
    """Generate folders/<name>.md content."""
    files = collect_folder_files(folder, repo_root, wikignore_patterns)
    stack = detect_stack(files)

    # Key definitions
    defs_sections: list[str] = []
    for f in files:
        if f.suffix.lower() in CODE_EXTENSIONS:
            defs = extract_definitions(f)
            if defs:
                rel = str(f.relative_to(repo_root))
                defs_sections.append(
                    f"**`{rel}`**: " + "; ".join(defs[:3])
                )
        if len(defs_sections) >= 6:
            break

    defs_body = "\n\n".join(defs_sections) if defs_sections else "_No top-level definitions found._"

    # Important files (first 8 real source files, not noise)
    important = [
        f"`{str(f.relative_to(repo_root))}#1-180`"
        for f in files[:8]
        if f.suffix.lower() in CODE_EXTENSIONS or f.suffix.lower() in {".md", ".toml", ".yaml", ".json"}
    ]
    important_body = "\n".join(f"- {l}" for l in important) or "_None found._"
    read_first = "\n".join(f"{i+1}. {l}" for i, l in enumerate(important[:8])) or "_None._"

    sources_body = "\n".join(f"- {l}" for l in important) or "_None._"

    return f"""# {folder.name}: Folder Guide

## Role

Project folder using {stack}.

## Detected Stack

{stack}

## Key Definitions

{defs_body}

## Important Files

{important_body}

## What To Read First

{read_first}

## Sources

{sources_body}
"""


def generate_repo_note(repo_root: Path) -> str:
    """repo-note.md is just the README verbatim."""
    readme = repo_root / "README.md"
    if readme.exists():
        return readme.read_text(errors="replace")
    return f"# {repo_root.name}\n\n_No README found._\n"


# ---------------------------------------------------------------------------
# index.json management
# ---------------------------------------------------------------------------

def load_index(wiki_dir: Path) -> dict:
    idx_path = wiki_dir / INDEX_FILE
    if not idx_path.exists():
        return {}
    try:
        return json.loads(idx_path.read_text())
    except json.JSONDecodeError:
        return {}


def save_index(wiki_dir: Path, index: dict) -> None:
    (wiki_dir / INDEX_FILE).write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n"
    )


def build_index(
    repo_root: Path,
    wiki_dir: Path,
    commit: str,
    wikignore_patterns: list[str],
    existing_index: dict,
) -> dict:
    """Rebuild index.json from the current wiki documents."""
    top_dirs = sorted(
        p for p in repo_root.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and not is_excluded(p.name, wikignore_patterns)
    )

    documents = []

    # repo-note (README)
    readme_files = [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}]
    documents.append({
        "depth": 0,
        "icon": "book",
        "id": "repo-note",
        "isRepoNote": True,
        "path": "repo-note.md",
        "sources": readme_files,
        "title": "Repo Note",
        "body": (wiki_dir / "repo-note.md").read_text(errors="replace") if (wiki_dir / "repo-note.md").exists() else "",
    })

    # overview
    documents.append({
        "depth": 0,
        "id": "overview",
        "isRepoNote": False,
        "path": "overview.md",
        "sources": readme_files,
        "title": f"{repo_root.name}: Project Overview",
        "body": (wiki_dir / "overview.md").read_text(errors="replace") if (wiki_dir / "overview.md").exists() else "",
    })

    # repository-layout
    layout_sources: list[dict] = [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}]
    for d in top_dirs[:3]:
        files = collect_folder_files(d, repo_root, wikignore_patterns)
        layout_sources += make_sources_for_index(files[:3], repo_root)
    documents.append({
        "depth": 1,
        "id": "repository-layout",
        "isRepoNote": False,
        "path": "repository-layout.md",
        "sources": layout_sources,
        "title": "Repository Layout and Subprojects",
        "body": (wiki_dir / "repository-layout.md").read_text(errors="replace") if (wiki_dir / "repository-layout.md").exists() else "",
    })

    # per-folder
    for folder in top_dirs:
        doc_path = wiki_dir / "folders" / f"{folder.name}.md"
        files = collect_folder_files(folder, repo_root, wikignore_patterns)
        sources = make_sources_for_index(files, repo_root)
        documents.append({
            "depth": 1,
            "id": folder.name,
            "isRepoNote": False,
            "path": f"folders/{folder.name}.md",
            "sources": sources,
            "title": f"{folder.name}: Folder Guide",
            "body": doc_path.read_text(errors="replace") if doc_path.exists() else "",
        })

    return {
        "commit": commit,
        "documents": documents,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "sync-wiki-script",
        "projectId": existing_index.get("projectId", ""),
        "projectName": repo_root.name,
        "version": existing_index.get("version", 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_repo_root(start: Path) -> Path:
    """Walk up to find the git root."""
    current = start.resolve()
    while True:
        if (current / ".git").exists():
            return current
        parent = current.parent
        if parent == current:
            raise RuntimeError(f"No git root found from {start}")
        current = parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Keep .ara/wiki/ in sync with repo HEAD")
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="Path to the repo root (default: auto-detect from cwd)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check staleness and regenerate but do not commit")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate even if wiki commit matches HEAD")
    parser.add_argument("--notify", action="store_true",
                        help="Write STALE marker if wiki is stale and cannot be updated")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress informational output; only print errors")
    args = parser.parse_args()

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    # --- Locate roots ---
    repo_root = args.repo_root or find_repo_root(Path.cwd())
    wiki_dir = repo_root / WIKI_DIR_NAME
    wiki_dir.mkdir(parents=True, exist_ok=True)
    (wiki_dir / "folders").mkdir(exist_ok=True)

    # --- Check current HEAD ---
    try:
        current_head = head_commit(repo_root)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    # --- Read existing index ---
    existing_index = load_index(wiki_dir)
    wiki_commit = existing_index.get("commit", "")

    log(f"Repo HEAD  : {current_head}")
    log(f"Wiki commit: {wiki_commit or '(none)'}")

    if wiki_commit == current_head and not args.force:
        log("Wiki is up-to-date. Nothing to do.")
        # Remove stale marker if it exists
        stale_marker = wiki_dir / STALE_MARKER
        if stale_marker.exists():
            stale_marker.unlink()
        return 0

    log(f"Wiki is stale (behind by ≥1 commit). Regenerating...")

    # --- Load wikignore ---
    wikignore_patterns = load_wikignore(wiki_dir)
    log(f"Wikignore patterns: {wikignore_patterns or '(none)'}")

    # --- Regenerate markdown docs ---
    commit = current_head

    # repo-note.md
    repo_note_content = generate_repo_note(repo_root)
    (wiki_dir / "repo-note.md").write_text(repo_note_content)
    log("  • repo-note.md")

    # overview.md
    overview_content = generate_overview(repo_root, wikignore_patterns, commit)
    (wiki_dir / "overview.md").write_text(overview_content)
    log("  • overview.md")

    # repository-layout.md
    layout_content = generate_layout(repo_root, wikignore_patterns, commit)
    (wiki_dir / "repository-layout.md").write_text(layout_content)
    log("  • repository-layout.md")

    # per-folder guides
    top_dirs = sorted(
        p for p in repo_root.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and not is_excluded(p.name, wikignore_patterns)
    )
    for folder in top_dirs:
        guide_content = generate_folder_guide(folder, repo_root, wikignore_patterns, commit)
        out_path = wiki_dir / "folders" / f"{folder.name}.md"
        out_path.write_text(guide_content)
        log(f"  • folders/{folder.name}.md")

    # Remove stale marker if it exists
    stale_marker = wiki_dir / STALE_MARKER
    if stale_marker.exists():
        stale_marker.unlink()

    # --- Rebuild index.json ---
    new_index = build_index(repo_root, wiki_dir, commit, wikignore_patterns, existing_index)
    save_index(wiki_dir, new_index)
    log(f"  • {INDEX_FILE} (commit → {commit})")

    if args.dry_run:
        log("Dry run complete. Changes written but not committed.")
        return 0

    # --- Commit ---
    try:
        result = commit_wiki(repo_root, wiki_dir, commit)
        if result == "nothing-to-commit":
            log("No meaningful changes detected. Wiki already reflects HEAD content.")
        else:
            log(f"Committed wiki update as {result}.")
    except RuntimeError as e:
        # Not fatal — maybe read-only, CI, detached HEAD
        msg = str(e)
        log(f"WARNING: Could not commit wiki changes: {msg}")
        if args.notify:
            (wiki_dir / STALE_MARKER).write_text(
                f"Wiki is stale as of {datetime.now(timezone.utc).isoformat()}\n"
                f"Repo HEAD: {current_head}\n"
                f"Wiki was at: {wiki_commit}\n"
                f"Commit failed: {msg}\n"
            )
            log(f"Wrote {WIKI_DIR_NAME}/{STALE_MARKER} to signal staleness.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
