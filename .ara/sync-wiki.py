#!/usr/bin/env python3
"""
sync-wiki.py — Keep .ara/wiki/ in sync with the x-algorithm codebase.

Usage:
    python3 .ara/sync-wiki.py [--repo-root REPO_ROOT] [--notify] [--check-only]

Options:
    --repo-root PATH   Root of the x-algorithm repo (default: auto-detected)
    --notify           Send macOS notification if wiki was updated or is stale
    --check-only       Only check staleness, don't regenerate
    --force            Regenerate even if HEAD commit matches wiki commit

How it works:
    1. Reads the current HEAD commit SHA from the repo.
    2. Compares against the commit recorded in .ara/wiki/index.json.
    3. If commits differ (or --force), walks the codebase to collect
       file summaries and regenerates index.json + per-page markdown files.
    4. Commits the updated wiki if running inside a git repo (auto-commit).
    5. Optionally sends a macOS notification via osascript.

Designed to run as:
    - A git post-commit hook  (.git/hooks/post-commit)
    - A daily launchd job     (com.ara.wiki-sync.plist)
    - Manually at any time
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# ── constants ──────────────────────────────────────────────────────────────────

WIKI_DIR_NAME = ".ara/wiki"
INDEX_FILE = "index.json"
OVERVIEW_FILE = "overview.md"
REPO_NOTE_FILE = "repo-note.md"
LAYOUT_FILE = "repository-layout.md"
FOLDERS_DIR = "folders"

# Staleness threshold: warn if wiki commit is this many commits behind HEAD
STALE_COMMIT_THRESHOLD = 1

# File extensions considered "source code" for the wiki
SOURCE_EXTENSIONS = {
    ".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".go", ".rb", ".java",
    ".cpp", ".c", ".h", ".swift", ".kt", ".md", ".toml", ".yaml", ".yml",
}

# Directories to skip entirely
SKIP_DIRS = {
    ".git", ".ara", "node_modules", "__pycache__", ".venv", "venv",
    "target", "dist", "build", ".build", "artifacts",
}

# Max lines to read per file for key-definition extraction
MAX_LINES_PER_FILE = 180

# ── git helpers ────────────────────────────────────────────────────────────────

def git(cmd: list[str], cwd: Path) -> str:
    result = subprocess.run(
        ["git"] + cmd, cwd=cwd, capture_output=True, text=True
    )
    return result.stdout.strip()


def get_head_commit(repo_root: Path) -> str:
    return git(["rev-parse", "--short", "HEAD"], repo_root)


def get_head_commit_full(repo_root: Path) -> str:
    return git(["rev-parse", "HEAD"], repo_root)


def get_commits_since(repo_root: Path, since_commit: str) -> list[str]:
    """Return commits between since_commit and HEAD (exclusive of since_commit)."""
    out = git(["log", "--oneline", f"{since_commit}..HEAD"], repo_root)
    return [line for line in out.splitlines() if line]


def get_changed_files(repo_root: Path, since_commit: str) -> list[str]:
    """Files changed between since_commit and HEAD."""
    out = git(["diff", "--name-only", since_commit, "HEAD"], repo_root)
    return [line for line in out.splitlines() if line]


def commit_wiki(repo_root: Path, wiki_dir: Path) -> bool:
    """Stage wiki directory and commit it. Returns True if committed."""
    status = git(["status", "--porcelain", str(wiki_dir.relative_to(repo_root))], repo_root)
    if not status:
        return False
    git(["add", str(wiki_dir.relative_to(repo_root))], repo_root)
    git(["commit", "-m", "docs(wiki): regenerate from latest codebase structure"], repo_root)
    return True


# ── filesystem helpers ─────────────────────────────────────────────────────────

def walk_source_files(repo_root: Path) -> list[Path]:
    """Return all source files in the repo, sorted."""
    files = []
    for root, dirs, filenames in os.walk(repo_root):
        root_path = Path(root)
        # Prune skipped directories in-place
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in filenames:
            p = root_path / fname
            if p.suffix in SOURCE_EXTENSIONS:
                files.append(p)
    return sorted(files)


def relative(path: Path, base: Path) -> str:
    return str(path.relative_to(base))


def read_lines(path: Path, max_lines: int = MAX_LINES_PER_FILE) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [f.readline() for _ in range(max_lines)]
    except OSError:
        return []


def extract_key_definitions(path: Path) -> list[str]:
    """
    Heuristic: pull top-level definitions from source files.
    Returns up to 3 definition snippets.
    """
    lines = read_lines(path)
    defs = []
    suffix = path.suffix

    patterns = []
    if suffix == ".py":
        patterns = [r"^(class|def|async def)\s+\w+"]
    elif suffix == ".rs":
        patterns = [r"^pub\s+(struct|enum|fn|trait|impl)\s+\w+"]
    elif suffix in {".ts", ".tsx", ".js", ".jsx"}:
        patterns = [r"^export\s+(default\s+)?(function|class|const|interface|type)\s+\w+"]
    elif suffix == ".go":
        patterns = [r"^(func|type|var|const)\s+\w+"]

    for line in lines:
        line = line.rstrip()
        if not line:
            continue
        for pat in patterns:
            if re.match(pat, line):
                defs.append(line[:120])
                if len(defs) >= 3:
                    return defs
    return defs


def detect_stack(files: list[Path]) -> str:
    """Detect primary language stack from file extensions."""
    ext_counts: dict[str, int] = {}
    for f in files:
        ext_counts[f.suffix] = ext_counts.get(f.suffix, 0) + 1
    if not ext_counts:
        return "Unknown"
    dominant = max(ext_counts, key=ext_counts.__getitem__)
    mapping = {
        ".py": "Python", ".rs": "Rust", ".ts": "TypeScript",
        ".tsx": "TypeScript/React", ".js": "JavaScript", ".go": "Go",
        ".java": "Java", ".swift": "Swift", ".kt": "Kotlin",
        ".cpp": "C++", ".c": "C",
    }
    return mapping.get(dominant, dominant.lstrip(".").title())


# ── wiki generation ────────────────────────────────────────────────────────────

def build_folder_index(repo_root: Path) -> dict[str, list[Path]]:
    """
    Map top-level folder name → list of source files within it.
    """
    index: dict[str, list[Path]] = {}
    for path in walk_source_files(repo_root):
        rel = path.relative_to(repo_root)
        parts = rel.parts
        if len(parts) < 2:
            folder = "__root__"
        else:
            folder = parts[0]
        if folder not in SKIP_DIRS:
            index.setdefault(folder, []).append(path)
    return index


def make_source_ref(path: Path, repo_root: Path, lines: tuple[int, int] = (1, MAX_LINES_PER_FILE)) -> dict:
    actual_lines = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            actual_lines = sum(1 for _ in f)
    except OSError:
        pass
    return {
        "path": relative(path, repo_root),
        "lineStart": lines[0],
        "lineEnd": min(lines[1], actual_lines),
    }


def generate_folder_page(folder: str, files: list[Path], repo_root: Path, commit: str) -> dict:
    """Generate an index.json document entry for a top-level folder."""
    stack = detect_stack(files)

    # Collect key definitions from top files
    key_defs_lines = []
    for f in files[:8]:
        defs = extract_key_definitions(f)
        if defs:
            rel = relative(f, repo_root)
            key_defs_lines.append(f"**`{rel}`**: {'; '.join(defs)}")

    # Important files (up to 8)
    important_files = [f"`{relative(f, repo_root)}#1-{MAX_LINES_PER_FILE}`" for f in files[:8]]

    body_parts = [
        f"# {folder}: Folder Guide\n",
        f"\n## Role\n\nProject folder using {stack}.\n",
        f"\n## Detected Stack\n\n{stack}\n",
    ]
    if key_defs_lines:
        body_parts.append("\n## Key Definitions\n\n" + "\n\n".join(key_defs_lines) + "\n")
    if important_files:
        body_parts.append("\n## Important Files\n\n" + "\n".join(f"- {x}" for x in important_files) + "\n")
        body_parts.append("\n## What To Read First\n\n" + "\n".join(
            f"{i+1}. {x}" for i, x in enumerate(important_files)
        ) + "\n")
    body_parts.append(f"\n## Sources\n\n" + "\n".join(
        f"- `{relative(f, repo_root)}#1-{MAX_LINES_PER_FILE}`" for f in files[:8]
    ) + "\n")

    sources = [make_source_ref(f, repo_root) for f in files[:10]]

    return {
        "depth": 1,
        "id": folder,
        "isRepoNote": False,
        "path": f"{FOLDERS_DIR}/{folder}.md",
        "sources": sources,
        "title": f"{folder}: Folder Guide",
        "body": "".join(body_parts),
    }


def generate_repo_note(repo_root: Path, commit: str) -> dict:
    """Generate repo-note entry from README.md."""
    readme = repo_root / "README.md"
    body = ""
    if readme.exists():
        with open(readme, encoding="utf-8", errors="replace") as f:
            body = f.read()
    return {
        "depth": 0,
        "icon": "book",
        "id": "repo-note",
        "isRepoNote": True,
        "path": REPO_NOTE_FILE,
        "sources": [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}],
        "title": "Repo Note",
        "body": body,
    }


def generate_overview(repo_root: Path, folder_index: dict[str, list[Path]], commit: str) -> dict:
    """Generate top-level project overview entry."""
    top_dirs = sorted(k for k in folder_index if k != "__root__")
    top_files = sorted(
        relative(f, repo_root) for f in walk_source_files(repo_root)
        if len(f.relative_to(repo_root).parts) == 1
    )

    body = f"""# {repo_root.name}: Project Overview

## Purpose

`{repo_root.name}` is documented from the top-level project sources below. The wiki keeps those sources attached so follow-up questions stay grounded in current files.

## Top-Level Structure

Directories:
{chr(10).join(f"- `{d}/`" for d in top_dirs)}

Top-level files:
{chr(10).join(f"- `{f}`" for f in top_files[:12])}

## Generated Wiki Shape

The wiki is organized as a repo note, a project overview, repository layout, and one page per major folder. Each page keeps a source list so the UI can show relevant source files before the markdown body.

Last regenerated from commit `{commit}`.

## Sources

- `README.md#1-180`
"""
    return {
        "depth": 0,
        "id": "overview",
        "isRepoNote": False,
        "path": OVERVIEW_FILE,
        "sources": [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}],
        "title": f"{repo_root.name}: Project Overview",
        "body": body,
    }


def generate_layout(repo_root: Path, folder_index: dict[str, list[Path]], commit: str) -> dict:
    """Generate repository layout entry."""
    top_dirs = sorted(k for k in folder_index if k != "__root__")

    sections = []
    sources = []
    for folder in top_dirs:
        files = folder_index[folder]
        stack = detect_stack(files)
        file_list = "\n".join(
            f"  - `{relative(f, repo_root)}`" for f in files[:5]
        )
        sections.append(f"### `{folder}/`\nStack: {stack}\n{file_list}")
        sources.extend(make_source_ref(f, repo_root) for f in files[:3])

    body = f"""# Repository Layout and Subprojects

This repo contains {len(top_dirs)} major subsystems that together implement the {repo_root.name} system.

{chr(10).join(sections)}

Wiki regenerated from commit `{commit}`.
"""
    return {
        "depth": 1,
        "id": "repository-layout",
        "isRepoNote": False,
        "path": LAYOUT_FILE,
        "sources": sources[:30],
        "title": "Repository Layout and Subprojects",
        "body": body,
    }


def regenerate_wiki(repo_root: Path, wiki_dir: Path, commit: str, full_commit: str) -> dict:
    """
    Regenerate index.json and all wiki markdown files.
    Returns the new index data.
    """
    wiki_dir.mkdir(parents=True, exist_ok=True)
    folders_dir = wiki_dir / FOLDERS_DIR
    folders_dir.mkdir(exist_ok=True)

    folder_index = build_folder_index(repo_root)
    top_folders = sorted(k for k in folder_index if k != "__root__")

    documents = []

    # 1. Repo note
    repo_note = generate_repo_note(repo_root, commit)
    documents.append(repo_note)
    (wiki_dir / REPO_NOTE_FILE).write_text(repo_note["body"], encoding="utf-8")

    # 2. Overview
    overview = generate_overview(repo_root, folder_index, commit)
    documents.append(overview)
    (wiki_dir / OVERVIEW_FILE).write_text(overview["body"], encoding="utf-8")

    # 3. Layout
    layout = generate_layout(repo_root, folder_index, commit)
    documents.append(layout)
    (wiki_dir / LAYOUT_FILE).write_text(layout["body"], encoding="utf-8")

    # 4. Per-folder pages
    for folder in top_folders:
        files = folder_index[folder]
        page = generate_folder_page(folder, files, repo_root, commit)
        documents.append(page)
        page_path = folders_dir / f"{folder}.md"
        page_path.write_text(page["body"], encoding="utf-8")

    # 5. index.json
    index = {
        "commit": commit,
        "documents": documents,
        "generatedAt": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "sync-wiki-script",
        "projectId": _stable_project_id(repo_root),
        "projectName": repo_root.name,
        "version": 1,
    }
    index_path = wiki_dir / INDEX_FILE
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[sync-wiki] Regenerated wiki at {wiki_dir} (commit {commit})")
    return index


def _stable_project_id(repo_root: Path) -> str:
    """Derive a stable UUID-like ID from the repo root path."""
    h = hashlib.sha256(str(repo_root).encode()).hexdigest()
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}".upper()


# ── staleness check ────────────────────────────────────────────────────────────

def check_staleness(repo_root: Path, wiki_dir: Path) -> dict:
    """
    Returns a dict with:
      - is_stale: bool
      - wiki_commit: str
      - head_commit: str
      - commits_behind: int
      - changed_files: list[str]
      - days_old: float  (days since wiki was generated)
    """
    index_path = wiki_dir / INDEX_FILE
    if not index_path.exists():
        return {"is_stale": True, "wiki_commit": None, "head_commit": get_head_commit(repo_root),
                "commits_behind": -1, "changed_files": [], "days_old": None, "reason": "no index.json"}

    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)

    wiki_commit = index.get("commit", "")
    generated_at_str = index.get("generatedAt", "")
    head_commit = get_head_commit(repo_root)

    # Days old
    days_old = None
    if generated_at_str:
        try:
            generated_at = datetime.datetime.strptime(generated_at_str, "%Y-%m-%dT%H:%M:%SZ")
            days_old = (datetime.datetime.utcnow() - generated_at).total_seconds() / 86400
        except ValueError:
            pass

    if wiki_commit == head_commit:
        return {
            "is_stale": False,
            "wiki_commit": wiki_commit,
            "head_commit": head_commit,
            "commits_behind": 0,
            "changed_files": [],
            "days_old": days_old,
            "reason": "up-to-date",
        }

    commits_behind = len(get_commits_since(repo_root, wiki_commit)) if wiki_commit else -1
    changed_files = get_changed_files(repo_root, wiki_commit) if wiki_commit else []

    return {
        "is_stale": commits_behind >= STALE_COMMIT_THRESHOLD,
        "wiki_commit": wiki_commit,
        "head_commit": head_commit,
        "commits_behind": commits_behind,
        "changed_files": changed_files,
        "days_old": days_old,
        "reason": f"{commits_behind} commits behind",
    }


# ── notification ───────────────────────────────────────────────────────────────

def notify(title: str, message: str) -> None:
    """Send a macOS notification via osascript."""
    script = f'display notification "{message}" with title "{title}"'
    subprocess.run(["osascript", "-e", script], capture_output=True)


# ── main ───────────────────────────────────────────────────────────────────────

def find_repo_root(start: Path) -> Path | None:
    """Walk up from start to find the git repo root."""
    cur = start.resolve()
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    return None


def main():
    parser = argparse.ArgumentParser(description="Sync .ara/wiki/ with codebase.")
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="Root of the repo (default: auto-detect from CWD)")
    parser.add_argument("--notify", action="store_true",
                        help="Send macOS notification on update or staleness")
    parser.add_argument("--check-only", action="store_true",
                        help="Only print staleness info, do not regenerate")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate even if commit matches")
    parser.add_argument("--auto-commit", action="store_true",
                        help="Auto-commit wiki changes after regeneration")
    args = parser.parse_args()

    repo_root = args.repo_root
    if repo_root is None:
        repo_root = find_repo_root(Path.cwd())
    if repo_root is None:
        print("[sync-wiki] ERROR: could not find git repo root", file=sys.stderr)
        sys.exit(1)

    repo_root = repo_root.resolve()
    wiki_dir = repo_root / WIKI_DIR_NAME

    staleness = check_staleness(repo_root, wiki_dir)
    head_commit = staleness["head_commit"]

    # Print staleness report
    print(f"[sync-wiki] HEAD:      {head_commit}")
    print(f"[sync-wiki] Wiki:      {staleness['wiki_commit'] or 'none'}")
    print(f"[sync-wiki] Status:    {staleness['reason']}")
    if staleness["days_old"] is not None:
        print(f"[sync-wiki] Age:       {staleness['days_old']:.1f} days")
    if staleness["changed_files"]:
        print(f"[sync-wiki] Changed:   {len(staleness['changed_files'])} files")
        for f in staleness["changed_files"][:10]:
            print(f"             - {f}")

    if args.check_only:
        if staleness["is_stale"] and args.notify:
            notify(
                "x-algorithm wiki is stale",
                f"Wiki is {staleness['commits_behind']} commits behind HEAD ({head_commit}). "
                f"Run: python3 .ara/sync-wiki.py"
            )
        sys.exit(0 if not staleness["is_stale"] else 1)

    # Regenerate if stale or forced
    if not staleness["is_stale"] and not args.force:
        print("[sync-wiki] Wiki is up-to-date. Nothing to do.")
        sys.exit(0)

    regenerate_wiki(repo_root, wiki_dir, head_commit, head_commit)

    if args.auto_commit:
        committed = commit_wiki(repo_root, wiki_dir)
        if committed:
            print(f"[sync-wiki] Auto-committed wiki update.")

    if args.notify:
        notify(
            "x-algorithm wiki updated",
            f"Wiki regenerated for commit {head_commit}. "
            f"{staleness['commits_behind']} commits added."
        )

    sys.exit(0)


if __name__ == "__main__":
    main()
