#!/usr/bin/env python3
"""
.ara/scripts/regenerate_wiki.py

Regenerates the .ara/wiki/ documentation for the x-algorithm repo.
Run this whenever source files change to keep the wiki in sync with code.

Usage:
    python3 .ara/scripts/regenerate_wiki.py [--repo-root PATH] [--dry-run]

The script:
1. Walks the repo and catalogues all source files by top-level folder.
2. Reads key files (README, entry points, important modules) up to a line cap.
3. Writes/updates .ara/wiki/index.json and each wiki page.
4. Stamps the wiki with the current HEAD commit so staleness is detectable.

Exit codes:
    0 — wiki updated (or already up-to-date with --check)
    1 — error
    2 — wiki is stale and --check was passed (CI-friendly)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # three levels up from .ara/scripts/
WIKI_DIR = REPO_ROOT / ".ara" / "wiki"
FOLDERS_DIR = WIKI_DIR / "folders"

# Top-level source folders that get their own wiki page
SOURCE_FOLDERS = [
    "candidate-pipeline",
    "grox",
    "home-mixer",
    "phoenix",
    "thunder",
]

# Files we always try to include as key sources for each folder
PRIORITY_FILENAMES = [
    "README.md",
    "ARCHITECTURE.md",
    "pyproject.toml",
    "Cargo.toml",
    "lib.rs",
    "__init__.py",
    "run_pipeline.py",
    "run_ranker.py",
    "run_retrieval.py",
]

# Max lines per source file captured in the index (keeps index.json manageable)
MAX_LINES_PER_SOURCE = 180

# Minimum number of changed lines to consider a wiki update "significant"
SIGNIFICANT_CHANGE_THRESHOLD = 5

# Files extensions tracked as "source" (used for change detection)
TRACKED_EXTENSIONS = {
    ".py", ".rs", ".ts", ".tsx", ".js", ".jsx",
    ".md", ".toml", ".json", ".yaml", ".yml",
    ".scala", ".java", ".kt", ".go", ".rb",
    ".html", ".css", ".scss",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def git(cmd: list[str], cwd: Path = REPO_ROOT) -> str:
    """Run a git command and return stdout. Raises on non-zero exit."""
    result = subprocess.run(
        ["git"] + cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(cmd)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def head_commit(repo_root: Path = REPO_ROOT) -> str:
    return git(["rev-parse", "--short", "HEAD"], cwd=repo_root)


def head_commit_full(repo_root: Path = REPO_ROOT) -> str:
    return git(["rev-parse", "HEAD"], cwd=repo_root)


def last_changed_files(since_commit: str, repo_root: Path = REPO_ROOT) -> list[str]:
    """Return list of files changed since `since_commit`."""
    try:
        out = git(["diff", "--name-only", since_commit, "HEAD"], cwd=repo_root)
        return [f for f in out.splitlines() if f]
    except RuntimeError:
        return []


def count_lines(path: Path) -> int:
    try:
        return sum(1 for _ in path.open("r", errors="replace"))
    except OSError:
        return 0


def file_source_entry(rel_path: str, file_path: Path) -> dict:
    """Build a sources[] entry for index.json."""
    n = count_lines(file_path)
    return {
        "path": rel_path,
        "lineStart": 1,
        "lineEnd": min(n, MAX_LINES_PER_SOURCE),
    }


def read_file_head(path: Path, max_lines: int = MAX_LINES_PER_SOURCE) -> str:
    lines = []
    try:
        with path.open("r", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                lines.append(line)
    except OSError:
        pass
    return "".join(lines)


def detect_stack(folder_path: Path) -> list[str]:
    """Detect language/framework stack from file extensions in a folder."""
    stacks = set()
    for f in folder_path.rglob("*"):
        if f.is_file():
            if f.suffix == ".py":
                stacks.add("Python")
            elif f.suffix == ".rs":
                stacks.add("Rust")
            elif f.suffix in (".ts", ".tsx"):
                stacks.add("TypeScript")
            elif f.suffix in (".js", ".jsx"):
                stacks.add("JavaScript")
            elif f.suffix in (".scala",):
                stacks.add("Scala")
    return sorted(stacks)


def key_files_for_folder(folder_path: Path, rel_folder: str, repo_root: Path = REPO_ROOT) -> list[tuple[str, Path]]:
    """
    Return (rel_path, abs_path) for key source files in this folder.
    Priority files come first, then other tracked files sorted by depth then name.
    """
    results_priority = []
    results_other = []
    seen = set()

    # Priority files first
    for fname in PRIORITY_FILENAMES:
        p = folder_path / fname
        if p.exists() and p not in seen:
            seen.add(p)
            rel = f"{rel_folder}/{fname}"
            results_priority.append((rel, p))

    # Walk the rest
    for f in sorted(folder_path.rglob("*")):
        if f.is_file() and f.suffix in TRACKED_EXTENSIONS and f not in seen:
            # Skip __pycache__, .git, build artefacts
            parts = f.relative_to(folder_path).parts
            if any(p.startswith(".") or p in ("__pycache__", "target", "node_modules", "dist", "build") for p in parts):
                continue
            seen.add(f)
            try:
                rel = str(f.relative_to(repo_root))
            except ValueError:
                rel = str(f.relative_to(folder_path.parent))
            results_other.append((rel, f))

    # Cap at a reasonable number to keep index manageable
    return results_priority + results_other[:20]


# ---------------------------------------------------------------------------
# Wiki page generators
# ---------------------------------------------------------------------------

def build_repo_note(readme_path: Path, commit: str) -> str:
    content = read_file_head(readme_path)
    # Extract first meaningful section as the repo note
    lines = content.splitlines()
    # Find the first ## heading after the title
    note_lines = []
    for line in lines[:60]:
        note_lines.append(line)
    return "\n".join(note_lines)


def build_overview(repo_root: Path, commit: str) -> str:
    folders = [d.name for d in sorted(repo_root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    files = [f.name for f in sorted(repo_root.iterdir()) if f.is_file() and not f.name.startswith(".")]

    lines = [
        "# x-algorithm: Project Overview",
        "",
        "## Purpose",
        "",
        "`x-algorithm` is documented from the top-level project sources below. The wiki keeps those sources attached so follow-up questions stay grounded in current files.",
        "",
        "## Top-Level Structure",
        "",
        "Directories:",
    ]
    for d in folders:
        lines.append(f"- `{d}/`")
    lines += ["", "Top-level files:"]
    for f in files:
        lines.append(f"- `{f}`")

    lines += [
        "",
        "## Generated Wiki Shape",
        "",
        "The wiki is organized as a repo note, a project overview, repository layout, and one page per major folder. Each page keeps a source list so the UI can show relevant source files before the markdown body.",
        "",
        f"Last regenerated from commit `{commit}`.",
        "",
        "## Sources",
        "",
        "- `README.md#1-180`",
    ]
    return "\n".join(lines)


def build_repository_layout(repo_root: Path, commit: str, source_folders: list[str]) -> str:
    lines = [
        "# Repository Layout and Subprojects",
        "",
        "## Folder Map",
        "",
    ]
    for folder in source_folders:
        fp = repo_root / folder
        if fp.exists():
            stack = detect_stack(fp)
            stack_str = ", ".join(stack) if stack else "unknown"
            lines.append(f"### `{folder}/`")
            lines.append(f"Stack: {stack_str}")
            # List immediate children
            children = sorted(fp.iterdir(), key=lambda p: (p.is_file(), p.name))
            for child in children[:15]:
                if child.name.startswith(".") or child.name in ("__pycache__", "target"):
                    continue
                suffix = "/" if child.is_dir() else ""
                lines.append(f"- `{child.name}{suffix}`")
            lines.append("")

    lines += [
        f"Wiki regenerated from commit `{commit}`.",
    ]
    return "\n".join(lines)


def build_folder_page(folder_name: str, folder_path: Path, commit: str, repo_root: Path = REPO_ROOT) -> tuple[str, list[dict]]:
    """
    Returns (markdown_content, sources_list_for_index).
    """
    stack = detect_stack(folder_path)
    stack_str = ", ".join(stack) if stack else "unknown"
    key_files = key_files_for_folder(folder_path, folder_name, repo_root=repo_root)

    sources = [file_source_entry(rel, abs_p) for rel, abs_p in key_files]

    lines = [
        f"# {folder_name}: Folder Guide",
        "",
        "## Role",
        "",
        f"Project folder using {stack_str}.",
        "",
        "## Detected Stack",
        "",
        stack_str,
        "",
    ]

    if key_files:
        lines += ["## Important Files", ""]
        for rel, abs_p in key_files:
            n = count_lines(abs_p)
            cap = min(n, MAX_LINES_PER_SOURCE)
            lines.append(f"- `{rel}#1-{cap}`")
        lines += [
            "",
            "## What To Read First",
            "",
        ]
        for i, (rel, abs_p) in enumerate(key_files[:8], 1):
            n = count_lines(abs_p)
            cap = min(n, MAX_LINES_PER_SOURCE)
            lines.append(f"{i}. `{rel}#1-{cap}`")
        lines += [""]

    lines += [
        "## Sources",
        "",
    ]
    for rel, abs_p in key_files:
        n = count_lines(abs_p)
        cap = min(n, MAX_LINES_PER_SOURCE)
        lines.append(f"- `{rel}#1-{cap}`")

    lines += ["", f"Wiki regenerated from commit `{commit}`."]

    return "\n".join(lines), sources


# ---------------------------------------------------------------------------
# Main index.json builder
# ---------------------------------------------------------------------------

def build_index(
    commit: str,
    project_id: str,
    project_name: str,
    model: str,
    readme_sources: list[dict],
    layout_sources: list[dict],
    folder_data: dict[str, list[dict]],
) -> dict:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    documents = [
        {
            "depth": 0,
            "icon": "book",
            "id": "repo-note",
            "isRepoNote": True,
            "path": "repo-note.md",
            "sources": readme_sources,
            "title": "Repo Note",
        },
        {
            "depth": 0,
            "id": "overview",
            "isRepoNote": False,
            "path": "overview.md",
            "sources": readme_sources,
            "title": f"{project_name}: Project Overview",
        },
        {
            "depth": 1,
            "id": "repository-layout",
            "isRepoNote": False,
            "path": "repository-layout.md",
            "sources": layout_sources,
            "title": "Repository Layout and Subprojects",
        },
    ]

    for folder_name, sources in folder_data.items():
        folder_id = f"folder-{folder_name}"
        documents.append({
            "depth": 0,
            "id": folder_id,
            "isRepoNote": False,
            "path": f"folders/{folder_name}.md",
            "sources": sources,
            "title": f"{folder_name}: Folder Guide",
        })

    return {
        "commit": commit,
        "documents": documents,
        "generatedAt": generated_at,
        "model": model,
        "projectId": project_id,
        "projectName": project_name,
        "version": 1,
    }


# ---------------------------------------------------------------------------
# Staleness check
# ---------------------------------------------------------------------------

def is_wiki_stale(wiki_dir: Path, repo_root: Path) -> tuple[bool, str, str]:
    """
    Returns (is_stale, current_commit, wiki_commit).
    Stale = wiki commit != HEAD, or any tracked file changed since wiki commit.
    """
    index_path = wiki_dir / "index.json"
    if not index_path.exists():
        current = head_commit(repo_root)
        return True, current, "(no wiki)"

    try:
        with index_path.open() as f:
            index = json.load(f)
        wiki_commit = index.get("commit", "unknown")
        current = head_commit(repo_root)
        if wiki_commit == current:
            return False, current, wiki_commit
        # Check if relevant files changed
        changed = last_changed_files(wiki_commit, repo_root)
        relevant = [
            f for f in changed
            if Path(f).suffix in TRACKED_EXTENSIONS and not f.startswith(".ara/")
        ]
        if relevant:
            return True, current, wiki_commit
        # Commits changed but no tracked source files — not stale
        return False, current, wiki_commit
    except (json.JSONDecodeError, KeyError, RuntimeError):
        current = head_commit(repo_root)
        return True, current, "(parse error)"


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def regenerate(repo_root: Path, wiki_dir: Path, dry_run: bool = False) -> dict:
    """
    Regenerate the wiki. Returns a summary dict.
    """
    folders_dir = wiki_dir / "folders"
    commit = head_commit(repo_root)

    # Read existing index for project metadata continuity
    existing_index_path = wiki_dir / "index.json"
    project_id = "FF2E3C0D-0071-40D9-865A-70EEC95A809B"
    project_name = "x-algorithm"
    model = "auto"
    if existing_index_path.exists():
        try:
            with existing_index_path.open() as f:
                existing = json.load(f)
            project_id = existing.get("projectId", project_id)
            project_name = existing.get("projectName", project_name)
            model = existing.get("model", model)
        except (json.JSONDecodeError, KeyError):
            pass

    readme_path = repo_root / "README.md"
    readme_sources = []
    if readme_path.exists():
        readme_sources = [file_source_entry("README.md", readme_path)]

    # Build folder pages
    folder_data = {}
    folder_pages = {}
    for folder_name in SOURCE_FOLDERS:
        fp = repo_root / folder_name
        if fp.exists():
            md_content, sources = build_folder_page(folder_name, fp, commit, repo_root=repo_root)
            folder_data[folder_name] = sources
            folder_pages[folder_name] = md_content

    # Build layout sources (union of all key sources across folders)
    layout_sources = readme_sources[:]
    for sources in folder_data.values():
        layout_sources.extend(sources[:3])  # top 3 per folder

    # Build index
    index = build_index(
        commit=commit,
        project_id=project_id,
        project_name=project_name,
        model=model,
        readme_sources=readme_sources,
        layout_sources=layout_sources,
        folder_data=folder_data,
    )

    if dry_run:
        print(f"[dry-run] Would update wiki for commit {commit}")
        print(f"[dry-run] Folders: {list(folder_pages.keys())}")
        return {"commit": commit, "dry_run": True, "folders": list(folder_pages.keys())}

    # Write files
    wiki_dir.mkdir(parents=True, exist_ok=True)
    folders_dir.mkdir(parents=True, exist_ok=True)

    with (wiki_dir / "index.json").open("w") as f:
        json.dump(index, f, indent=2, sort_keys=True)
        f.write("\n")

    with (wiki_dir / "repo-note.md").open("w") as f:
        f.write(build_repo_note(readme_path, commit) + "\n")

    with (wiki_dir / "overview.md").open("w") as f:
        f.write(build_overview(repo_root, commit) + "\n")

    with (wiki_dir / "repository-layout.md").open("w") as f:
        f.write(build_repository_layout(repo_root, commit, SOURCE_FOLDERS) + "\n")

    for folder_name, content in folder_pages.items():
        (folders_dir / f"{folder_name}.md").write_text(content + "\n")

    return {
        "commit": commit,
        "dry_run": False,
        "folders": list(folder_pages.keys()),
        "files_written": 4 + len(folder_pages),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate .ara/wiki/ for x-algorithm")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Path to repo root")
    parser.add_argument("--dry-run", action="store_true", help="Print what would change without writing")
    parser.add_argument("--check", action="store_true", help="Exit 2 if wiki is stale (CI mode)")
    parser.add_argument("--force", action="store_true", help="Regenerate even if wiki is up-to-date")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    wiki_dir = repo_root / ".ara" / "wiki"

    # Staleness check
    stale, current_commit, wiki_commit = is_wiki_stale(wiki_dir, repo_root)

    if args.check:
        if stale:
            print(f"STALE: wiki is at {wiki_commit}, HEAD is {current_commit}", file=sys.stderr)
            return 2
        print(f"OK: wiki is current at {current_commit}")
        return 0

    if not stale and not args.force:
        print(f"Wiki is already current at commit {current_commit}. Use --force to regenerate anyway.")
        return 0

    if stale:
        print(f"Wiki is stale (wiki={wiki_commit}, HEAD={current_commit}). Regenerating...")
    else:
        print(f"Forcing wiki regeneration at commit {current_commit}...")

    summary = regenerate(repo_root, wiki_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(f"[dry-run] No files written.")
    else:
        print(f"Wiki updated: {summary['files_written']} files written for commit {summary['commit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
