#!/usr/bin/env python3
"""
update_wiki.py — Ara wiki sync script for the x-algorithm repo.

Checks whether the .ara/wiki/ documentation is in sync with the latest commit.
When code has changed since the wiki was last generated, rebuilds the wiki
markdown files and updates index.json.

Usage:
    python3 scripts/update_wiki.py [--force] [--notify] [--repo-path PATH]

Flags:
    --force       Regenerate wiki even if commit hasn't changed.
    --notify      Post a macOS notification if the wiki was stale.
    --repo-path   Override the repo root (default: auto-detected from script location).
    --dry-run     Show what would change but don't write files.

Exit codes:
    0  Wiki was already up to date (or was regenerated successfully).
    1  Error (git not found, wiki dir missing, etc.).
    2  Wiki is stale and --dry-run was passed.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FOLDERS = ["candidate-pipeline", "grox", "home-mixer", "phoenix", "thunder"]
MAX_LINES = 180  # match original wiki source slice size


def run(cmd, cwd=None, capture=True):
    result = subprocess.run(
        cmd, cwd=cwd, capture_output=capture, text=True
    )
    return result.stdout.strip(), result.returncode


def git_head_commit(repo: Path) -> str:
    out, code = run(["git", "rev-parse", "--short", "HEAD"], cwd=repo)
    if code != 0:
        raise RuntimeError(f"git rev-parse failed in {repo}")
    return out


def git_files_changed_since(repo: Path, since_commit: str) -> list[str]:
    """Return list of files changed between since_commit and HEAD."""
    out, code = run(
        ["git", "diff", "--name-only", since_commit, "HEAD"], cwd=repo
    )
    if code != 0:
        # Fallback: assume everything changed (e.g. rebased history)
        return ["<all>"]
    return [l for l in out.splitlines() if l.strip()]


def notify_macos(title: str, message: str):
    script = f'display notification "{message}" with title "{title}"'
    subprocess.run(["osascript", "-e", script], capture_output=True)


def read_head_lines(path: Path, max_lines: int = MAX_LINES) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [l.rstrip() for l in f.readlines()[:max_lines]]
    except FileNotFoundError:
        return []


def collect_source_files(folder: Path, extensions=None) -> list[Path]:
    """Return notable source files inside a folder, sorted."""
    if extensions is None:
        extensions = {".py", ".rs", ".ts", ".js", ".toml", ".md"}
    files = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix in extensions:
            # Skip compiled/cache dirs
            parts = set(p.parts)
            if "__pycache__" in parts or ".git" in parts:
                continue
            files.append(p)
    return files


def detect_stack(files: list[Path]) -> str:
    suffixes = {p.suffix for p in files}
    langs = []
    if ".rs" in suffixes:
        langs.append("Rust")
    if ".py" in suffixes:
        langs.append("Python")
    if ".ts" in suffixes or ".js" in suffixes:
        langs.append("JavaScript")
    return ", ".join(langs) if langs else "Unknown"


def source_entry(rel_path: str, line_start: int, line_end: int) -> dict:
    return {"lineEnd": line_end, "lineStart": line_start, "path": rel_path}


# ---------------------------------------------------------------------------
# Wiki page generators
# ---------------------------------------------------------------------------

def build_repo_note(repo: Path, commit: str) -> tuple[str, list[dict]]:
    readme = repo / "README.md"
    lines = read_head_lines(readme)
    content = "\n".join(lines)
    sources = [source_entry("README.md", 1, min(len(lines), MAX_LINES))]
    return content, sources


def build_overview(repo: Path, commit: str) -> tuple[str, list[dict]]:
    top_dirs = sorted(
        [d.name for d in repo.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    top_files = sorted(
        [f.name for f in repo.iterdir() if f.is_file() and not f.name.startswith(".")]
    )

    dir_bullets = "\n".join(f"- `{d}/`" for d in top_dirs)
    file_bullets = "\n".join(f"- `{f}`" for f in top_files)

    lines_out = [
        "# x-algorithm: Project Overview",
        "",
        "## Purpose",
        "",
        "`x-algorithm` is documented from the top-level project sources below. The wiki keeps those sources attached so follow-up questions stay grounded in current files.",
        "",
        "## Top-Level Structure",
        "",
        "Directories:",
        dir_bullets,
        "",
        "Top-level files:",
        file_bullets,
        "",
        "## Generated Wiki Shape",
        "",
        "The wiki is organized as a repo note, a project overview, repository layout, and one page per major folder. Each page keeps a source list so the UI can show relevant source files before the markdown body.",
        "",
        f"Last regenerated from commit `{commit}`.",
        "",
        "## Sources",
        "",
        f"- `README.md#1-{MAX_LINES}`",
    ]
    sources = [source_entry("README.md", 1, MAX_LINES)]
    return "\n".join(lines_out) + "\n", sources


def build_repository_layout(repo: Path, commit: str) -> tuple[str, list[dict]]:
    """Build a layout page that summarises each top-level folder."""
    sources = []
    folder_summaries = []

    # Always include README as a source
    readme_lines = read_head_lines(repo / "README.md")
    sources.append(source_entry("README.md", 1, min(len(readme_lines), MAX_LINES)))

    for folder_name in FOLDERS:
        folder = repo / folder_name
        if not folder.exists():
            continue
        src_files = collect_source_files(folder)[:8]  # top 8 most notable
        stack = detect_stack(src_files)
        file_bullets = "\n".join(f"  - `{p.relative_to(repo)}`" for p in src_files[:5])
        folder_summaries.append(
            f"### `{folder_name}/`\nStack: {stack}\n{file_bullets}"
        )
        # Add first few source files to sources list
        for p in src_files[:3]:
            rel = str(p.relative_to(repo))
            lines = read_head_lines(p)
            sources.append(source_entry(rel, 1, min(len(lines), MAX_LINES)))

    body = "\n\n".join(folder_summaries)
    lines_out = [
        "# Repository Layout and Subprojects",
        "",
        "This repo contains five major subsystems that together implement the X For You feed.",
        "",
        body,
        "",
        f"Wiki regenerated from commit `{commit}`.",
    ]
    return "\n".join(lines_out) + "\n", sources


def build_folder_page(repo: Path, folder_name: str, commit: str) -> tuple[str, list[dict]]:
    folder = repo / folder_name
    src_files = collect_source_files(folder)
    stack = detect_stack(src_files)
    sources = []

    # Build "important files" list from all source files
    important = src_files[:11]
    file_list = "\n".join(
        f"- `{p.relative_to(repo)}#1-{MAX_LINES}`" for p in important
    )
    read_first = "\n".join(
        f"{i+1}. `{p.relative_to(repo)}#1-{MAX_LINES}`"
        for i, p in enumerate(important[:8])
    )
    all_sources_list = "\n".join(
        f"- `{p.relative_to(repo)}#1-{MAX_LINES}`" for p in src_files
    )

    for p in src_files:
        rel = str(p.relative_to(repo))
        lines = read_head_lines(p)
        end = min(len(lines), MAX_LINES)
        sources.append(source_entry(rel, 1, end))

    # Build a short textual summary by reading key files
    summary_parts = []
    for p in src_files[:4]:
        lines = read_head_lines(p, max_lines=30)
        # Extract doc comments and function signatures
        defs = []
        for line in lines:
            stripped = line.strip()
            # Python/Rust/JS function/struct/class definitions
            if re.match(r"^(pub (fn|struct|enum|mod)|fn |class |def |async def )", stripped):
                defs.append(stripped[:80])
            # Rust/Python doc comments
            elif stripped.startswith("///") or (stripped.startswith('"""') and len(stripped) > 6):
                defs.append(stripped[:80])
        if defs:
            rel = str(p.relative_to(repo))
            summary_parts.append(f"**`{rel}`**: " + "; ".join(defs[:3]))

    summary_text = "\n\n".join(summary_parts) if summary_parts else f"Implements the {folder_name} subsystem."

    lines_out = [
        f"# {folder_name}: Folder Guide",
        "",
        "## Role",
        "",
        f"Project folder using {stack}.",
        "",
        "## Detected Stack",
        "",
        stack,
        "",
        "## Key Definitions",
        "",
        summary_text,
        "",
        "## Important Files",
        "",
        file_list,
        "",
        "## What To Read First",
        "",
        read_first,
        "",
        "## Sources",
        "",
        all_sources_list,
        "",
        f"Wiki regenerated from commit `{commit}`.",
    ]
    return "\n".join(lines_out) + "\n", sources


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(
    repo: Path,
    commit: str,
    existing_index: dict,
    doc_sources: dict[str, list[dict]],
) -> dict:
    now = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    documents = [
        {
            "depth": 0,
            "icon": "book",
            "id": "repo-note",
            "isRepoNote": True,
            "path": "repo-note.md",
            "sources": doc_sources.get("repo-note", []),
            "title": "Repo Note",
        },
        {
            "depth": 0,
            "id": "overview",
            "isRepoNote": False,
            "path": "overview.md",
            "sources": doc_sources.get("overview", []),
            "title": "x-algorithm: Project Overview",
        },
        {
            "depth": 1,
            "id": "repository-layout",
            "isRepoNote": False,
            "path": "repository-layout.md",
            "sources": doc_sources.get("repository-layout", []),
            "title": "Repository Layout and Subprojects",
        },
    ]

    for folder_name in FOLDERS:
        folder_id = f"folder-{folder_name}"
        documents.append({
            "depth": 0,
            "id": folder_id,
            "isRepoNote": False,
            "path": f"folders/{folder_name}.md",
            "sources": doc_sources.get(folder_id, []),
            "title": f"{folder_name}: Folder Guide",
        })

    return {
        "commit": commit,
        "documents": documents,
        "generatedAt": now,
        "model": existing_index.get("model", "auto"),
        "projectId": existing_index.get("projectId", ""),
        "projectName": existing_index.get("projectName", "x-algorithm"),
        "version": existing_index.get("version", 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Sync .ara/wiki/ with repo HEAD.")
    parser.add_argument("--force", action="store_true", help="Regenerate even if commit matches.")
    parser.add_argument("--notify", action="store_true", help="Send macOS notification if wiki was stale.")
    parser.add_argument("--dry-run", action="store_true", help="Print what would change, don't write.")
    parser.add_argument("--repo-path", default=None, help="Path to repo root.")
    args = parser.parse_args()

    # Locate repo root
    if args.repo_path:
        repo = Path(args.repo_path).resolve()
    else:
        # Script lives at <repo>/scripts/update_wiki.py
        repo = Path(__file__).resolve().parent.parent

    wiki_dir = repo / ".ara" / "wiki"
    folders_dir = wiki_dir / "folders"
    index_path = wiki_dir / "index.json"

    if not wiki_dir.exists():
        print(f"ERROR: wiki dir not found: {wiki_dir}", file=sys.stderr)
        sys.exit(1)

    # Read current state
    existing_index = {}
    if index_path.exists():
        with open(index_path) as f:
            existing_index = json.load(f)

    wiki_commit = existing_index.get("commit", "")
    head_commit = git_head_commit(repo)

    if wiki_commit == head_commit and not args.force:
        print(f"Wiki is up to date at commit {head_commit}. Nothing to do.")
        sys.exit(0)

    # Determine what changed (for logging / significance check)
    changed_files = []
    if wiki_commit:
        try:
            changed_files = git_files_changed_since(repo, wiki_commit)
        except Exception:
            changed_files = ["<unknown>"]

    # Filter to only code/docs changes (skip binary, artifacts, lock files)
    sig_extensions = {".py", ".rs", ".ts", ".js", ".toml", ".md", ".json"}
    significant = [
        f for f in changed_files
        if Path(f).suffix in sig_extensions or f == "<all>" or f == "<unknown>"
    ]

    if not significant and not args.force:
        print(
            f"Only non-code files changed since {wiki_commit}. Skipping wiki update.\n"
            f"Changed: {changed_files}"
        )
        # Still update index commit pointer so we don't re-check every run
        if not args.dry_run:
            existing_index["commit"] = head_commit
            existing_index["generatedAt"] = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
            with open(index_path, "w") as f:
                json.dump(existing_index, f, indent=2)
        sys.exit(0)

    print(f"Wiki stale: was at {wiki_commit}, HEAD is {head_commit}")
    print(f"Significant changed files ({len(significant)}): {significant[:10]}")

    if args.dry_run:
        print("--dry-run: would regenerate wiki. Exiting with code 2.")
        if args.notify:
            notify_macos(
                "x-algorithm wiki stale",
                f"Wiki is at {wiki_commit}, code HEAD is {head_commit}. {len(significant)} files changed.",
            )
        sys.exit(2)

    # Regenerate all wiki pages
    doc_sources: dict[str, list[dict]] = {}
    folders_dir.mkdir(parents=True, exist_ok=True)

    # repo-note
    content, sources = build_repo_note(repo, head_commit)
    (wiki_dir / "repo-note.md").write_text(content, encoding="utf-8")
    doc_sources["repo-note"] = sources

    # overview
    content, sources = build_overview(repo, head_commit)
    (wiki_dir / "overview.md").write_text(content, encoding="utf-8")
    doc_sources["overview"] = sources

    # repository-layout
    content, sources = build_repository_layout(repo, head_commit)
    (wiki_dir / "repository-layout.md").write_text(content, encoding="utf-8")
    doc_sources["repository-layout"] = sources

    # per-folder pages
    for folder_name in FOLDERS:
        folder = repo / folder_name
        if not folder.exists():
            print(f"  Skipping {folder_name} (not found)")
            continue
        content, sources = build_folder_page(repo, folder_name, head_commit)
        (folders_dir / f"{folder_name}.md").write_text(content, encoding="utf-8")
        doc_sources[f"folder-{folder_name}"] = sources
        print(f"  Wrote folders/{folder_name}.md ({len(sources)} sources)")

    # index.json
    new_index = build_index(repo, head_commit, existing_index, doc_sources)
    with open(index_path, "w") as f:
        json.dump(new_index, f, indent=2)
    print(f"Wrote index.json (commit={head_commit}, docs={len(new_index['documents'])})")

    if args.notify:
        notify_macos(
            "x-algorithm wiki updated",
            f"Wiki regenerated for commit {head_commit}. {len(significant)} file(s) changed.",
        )

    print("Done.")
    sys.exit(0)


if __name__ == "__main__":
    main()
