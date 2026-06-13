#!/usr/bin/env python3
"""
.ara/scripts/sync_wiki.py
--------------------------
Wiki synchronisation script for x-algorithm.

Reads the live repo state (README, per-folder source files, git log) and
regenerates .ara/wiki/ in-place, then optionally commits the result on the
main branch (or the currently checked-out branch).

Usage
-----
    python .ara/scripts/sync_wiki.py [--repo REPO_ROOT] [--commit] [--check-only]

Options
-------
    --repo REPO_ROOT   Path to the x-algorithm repository root.
                       Defaults to the directory two levels above this script
                       (i.e. <repo>/.ara/scripts/sync_wiki.py → <repo>).
    --commit           After regenerating the wiki, stage and commit the
                       changes to the current branch.
    --check-only       Exit with code 1 if the wiki is stale (commit in
                       index.json differs from HEAD); do not regenerate.
    --notify           Print a human-readable staleness notice to stdout.
                       Implies --check-only behaviour first; if stale, also
                       regenerates and prints a summary.

Exit codes
----------
    0  Wiki is up-to-date (or was successfully regenerated).
    1  Wiki is stale (--check-only) or regeneration failed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], cwd: Path) -> str:
    """Run a subprocess, return stdout, raise on error."""
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command {cmd!r} failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )
    return result.stdout.strip()


def _head_commit(repo: Path) -> str:
    return _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo)


def _head_commit_long(repo: Path) -> str:
    return _run(["git", "rev-parse", "HEAD"], cwd=repo)


def _head_timestamp(repo: Path) -> str:
    """ISO-8601 timestamp of HEAD commit."""
    ts = _run(["git", "log", "-1", "--format=%cI"], cwd=repo)
    return ts


def _list_top_dirs(repo: Path) -> list[str]:
    """Return top-level directories that contain source code (not hidden)."""
    dirs = []
    for p in sorted(repo.iterdir()):
        if p.is_dir() and not p.name.startswith("."):
            dirs.append(p.name)
    return dirs


def _list_top_files(repo: Path) -> list[str]:
    """Return top-level files (not hidden, not in subdirs)."""
    files = []
    for p in sorted(repo.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            files.append(p.name)
    return files


def _read_file_safe(path: Path, max_lines: int = 180) -> str:
    """Read a text file, returning at most max_lines lines. Returns '' on binary/error."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[:max_lines])
    except Exception:
        return ""


def _detect_stack(folder: Path) -> str:
    """Guess the primary stack of a folder from the files it contains."""
    files = [f.name for f in folder.rglob("*") if f.is_file()]
    ext_counts: dict[str, int] = {}
    for fn in files:
        ext = fn.rsplit(".", 1)[-1].lower() if "." in fn else ""
        if ext:
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
    for ext, lang in [("rs", "Rust"), ("py", "Python"), ("ts", "TypeScript"),
                       ("js", "JavaScript"), ("go", "Go"), ("java", "Java")]:
        if ext_counts.get(ext, 0) > 0:
            return lang
    return "Unknown"


def _important_files(folder: Path, repo: Path, limit: int = 8) -> list[str]:
    """Return relative (to repo) paths of the most relevant files in a folder."""
    extensions = {".rs", ".py", ".ts", ".go", ".java", ".js", ".md"}
    candidates: list[Path] = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix in extensions:
            # Skip lock files and binary-ish generated files
            if p.suffix in {".lock"} or p.name.endswith(".zip"):
                continue
            candidates.append(p)
    # Prefer README and top-level files
    def sort_key(p: Path) -> tuple[int, str]:
        depth = len(p.relative_to(folder).parts)
        is_readme = p.name.lower().startswith("readme") or p.name.lower().startswith("lib")
        return (0 if is_readme else depth, str(p))
    candidates.sort(key=sort_key)
    return [str(p.relative_to(repo)) for p in candidates[:limit]]


def _key_definitions(folder: Path, repo: Path) -> dict[str, str]:
    """Extract first public type/class/fn definitions from key files."""
    defs: dict[str, str] = {}
    important = _important_files(folder, repo, limit=4)
    for rel in important:
        path = repo / rel
        if not path.is_file():
            continue
        content = _read_file_safe(path)
        snippets: list[str] = []
        for line in content.splitlines():
            stripped = line.strip()
            if path.suffix == ".rs":
                if stripped.startswith("pub struct ") or stripped.startswith("pub enum ") \
                        or stripped.startswith("pub fn ") or stripped.startswith("impl "):
                    snippets.append(stripped.rstrip("{").strip())
                    if len(snippets) >= 3:
                        break
            elif path.suffix == ".py":
                if stripped.startswith("class ") or stripped.startswith("def ") \
                        or stripped.startswith("async def "):
                    snippets.append(stripped.rstrip(":").strip())
                    if len(snippets) >= 3:
                        break
        if snippets:
            defs[rel] = "; ".join(snippets)
    return defs


# ---------------------------------------------------------------------------
# Wiki page generators
# ---------------------------------------------------------------------------

def _generate_repo_note(repo: Path, commit: str) -> dict[str, Any]:
    """Generate the repo-note document (verbatim README)."""
    readme_path = repo / "README.md"
    body = _read_file_safe(readme_path, max_lines=400)
    return {
        "depth": 0,
        "icon": "book",
        "id": "repo-note",
        "isRepoNote": True,
        "path": "repo-note.md",
        "sources": [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}],
        "title": "Repo Note",
        "body": body,
    }


def _generate_overview(repo: Path, commit: str) -> dict[str, Any]:
    """Generate the top-level project overview page."""
    dirs = _list_top_dirs(repo)
    files = _list_top_files(repo)

    dir_list = "\n".join(f"- `{d}/`" for d in dirs)
    file_list = "\n".join(f"- `{f}`" for f in files)

    body = textwrap.dedent(f"""\
        # x-algorithm: Project Overview

        ## Purpose

        `x-algorithm` is documented from the top-level project sources below. The wiki keeps those sources attached so follow-up questions stay grounded in current files.

        ## Top-Level Structure

        Directories:
        {dir_list}

        Top-level files:
        {file_list}

        ## Generated Wiki Shape

        The wiki is organized as a repo note, a project overview, repository layout, and one page per major folder. Each page keeps a source list so the UI can show relevant source files before the markdown body.

        Last regenerated from commit `{commit}`.

        ## Sources

        - `README.md#1-180`
    """)
    return {
        "depth": 0,
        "id": "overview",
        "isRepoNote": False,
        "path": "overview.md",
        "sources": [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}],
        "title": "x-algorithm: Project Overview",
        "body": body,
    }


def _generate_repository_layout(repo: Path, commit: str) -> dict[str, Any]:
    """Generate the repository layout page."""
    dirs = _list_top_dirs(repo)
    sections: list[str] = []
    all_sources: list[dict] = [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}]

    for d in dirs:
        folder = repo / d
        stack = _detect_stack(folder)
        imp = _important_files(folder, repo, limit=5)
        file_list = "\n".join(f"  - `{f}`" for f in imp)
        sections.append(f"### `{d}/`\nStack: {stack}\n{file_list}")
        for f in imp[:3]:
            all_sources.append({
                "lineEnd": 180,
                "lineStart": 1,
                "path": f,
            })

    sections_text = "\n\n".join(sections)
    body = textwrap.dedent(f"""\
        # Repository Layout and Subprojects

        This repo contains {len(dirs)} major subsystems that together implement the x-algorithm system.

        {sections_text}

        Wiki regenerated from commit `{commit}`.
    """)
    return {
        "depth": 1,
        "id": "repository-layout",
        "isRepoNote": False,
        "path": "repository-layout.md",
        "sources": all_sources,
        "title": "Repository Layout and Subprojects",
        "body": body,
    }


def _generate_folder_page(folder_name: str, repo: Path, commit: str) -> dict[str, Any]:
    """Generate a per-folder wiki page."""
    folder = repo / folder_name
    stack = _detect_stack(folder)
    imp = _important_files(folder, repo, limit=8)
    key_defs = _key_definitions(folder, repo)

    # Sources list
    sources: list[dict] = []
    for f in imp:
        path = repo / f
        line_count = len(path.read_text(encoding="utf-8", errors="replace").splitlines()) if path.is_file() else 0
        sources.append({
            "lineEnd": min(line_count, 180),
            "lineStart": 1,
            "path": f,
        })

    # Key definitions section
    defs_section = ""
    if key_defs:
        defs_lines = []
        for rel, snippet in key_defs.items():
            defs_lines.append(f"**`{rel}`**: {snippet}")
        defs_section = "## Key Definitions\n\n" + "\n\n".join(defs_lines) + "\n\n"

    # Important files section
    imp_list = "\n".join(f"- `{f}#1-180`" for f in imp)
    read_first = "\n".join(f"{i+1}. `{f}#1-180`" for i, f in enumerate(imp))
    src_list = "\n".join(f"- `{f}#1-180`" for f in imp)

    body = textwrap.dedent(f"""\
        # {folder_name}: Folder Guide

        ## Role

        Project folder using {stack}.

        ## Detected Stack

        {stack}

        {defs_section}## Important Files

        {imp_list}

        ## What To Read First

        {read_first}

        ## Sources

        {src_list}
    """)
    return {
        "depth": 1,
        "id": folder_name,
        "isRepoNote": False,
        "path": f"folders/{folder_name}.md",
        "sources": sources,
        "title": f"{folder_name}: Folder Guide",
        "body": body,
    }


# ---------------------------------------------------------------------------
# Main regeneration
# ---------------------------------------------------------------------------

def regenerate_wiki(repo: Path) -> list[dict[str, Any]]:
    """Regenerate all wiki documents from the current repo state."""
    commit = _head_commit(repo)
    dirs = _list_top_dirs(repo)

    documents: list[dict[str, Any]] = [
        _generate_repo_note(repo, commit),
        _generate_overview(repo, commit),
        _generate_repository_layout(repo, commit),
    ]
    for d in dirs:
        documents.append(_generate_folder_page(d, repo, commit))

    return documents


def write_wiki(repo: Path, documents: list[dict[str, Any]]) -> None:
    """Write all wiki pages and the index.json to disk."""
    wiki_dir = repo / ".ara" / "wiki"
    folders_dir = wiki_dir / "folders"
    wiki_dir.mkdir(parents=True, exist_ok=True)
    folders_dir.mkdir(parents=True, exist_ok=True)

    commit = _head_commit(repo)

    for doc in documents:
        out_path = wiki_dir / doc["path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc["body"], encoding="utf-8")

    # Build index.json — mirrors the existing format
    index = {
        "commit": commit,
        "documents": documents,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "sync-wiki-script",
        "projectId": "FF2E3C0D-0071-40D9-865A-70EEC95A809B",
        "projectName": "x-algorithm",
        "version": 1,
    }
    (wiki_dir / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def is_wiki_stale(repo: Path) -> tuple[bool, str, str]:
    """
    Check whether the wiki is out of date.

    Returns (is_stale, wiki_commit, head_commit).
    """
    index_path = repo / ".ara" / "wiki" / "index.json"
    if not index_path.exists():
        head = _head_commit(repo)
        return True, "<missing>", head
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        wiki_commit = index.get("commit", "<unknown>")
    except Exception:
        return True, "<corrupt>", _head_commit(repo)
    head = _head_commit(repo)
    return wiki_commit != head, wiki_commit, head


def commit_wiki(repo: Path) -> None:
    """Stage and commit any changes in .ara/wiki/ on the current branch."""
    _run(["git", "add", ".ara/wiki/"], cwd=repo)
    # Check if there is anything to commit
    status = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=repo,
    )
    if status.returncode == 0:
        print("Wiki already up-to-date; nothing to commit.")
        return
    head = _head_commit(repo)
    msg = f"docs(wiki): regenerate wiki from commit {head}\n\nAuto-updated by .ara/scripts/sync_wiki.py"
    _run(["git", "commit", "-m", msg], cwd=repo)
    print(f"Wiki committed (source commit: {head}).")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    script_dir = Path(__file__).resolve().parent
    default_repo = script_dir.parent.parent  # <repo>/.ara/scripts → <repo>
    parser.add_argument("--repo", default=str(default_repo),
                        help="Path to the x-algorithm repository root.")
    parser.add_argument("--commit", action="store_true",
                        help="Commit the regenerated wiki to the current branch.")
    parser.add_argument("--check-only", action="store_true",
                        help="Exit 1 if stale, do not regenerate.")
    parser.add_argument("--notify", action="store_true",
                        help="Print a staleness notice; regenerate if stale.")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists() and not (repo / ".git").is_file():
        print(f"ERROR: {repo} does not appear to be a git repo root.", file=sys.stderr)
        return 1

    stale, wiki_commit, head_commit = is_wiki_stale(repo)

    if args.check_only:
        if stale:
            print(f"STALE: wiki is at {wiki_commit}, HEAD is {head_commit}.")
            return 1
        print(f"OK: wiki matches HEAD ({head_commit}).")
        return 0

    if args.notify and not stale:
        print(f"Wiki is current (commit {head_commit}). No action needed.")
        return 0

    if stale or args.notify:
        if stale:
            print(f"Wiki is stale (wiki={wiki_commit}, HEAD={head_commit}). Regenerating...")
        else:
            print("Regenerating wiki on request...")

    documents = regenerate_wiki(repo)
    write_wiki(repo, documents)
    print(f"Wiki regenerated: {len(documents)} documents written to {repo / '.ara' / 'wiki'}.")

    if args.commit:
        commit_wiki(repo)

    return 0


if __name__ == "__main__":
    sys.exit(main())
