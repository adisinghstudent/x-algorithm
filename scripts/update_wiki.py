#!/usr/bin/env python3
"""
update_wiki.py — Keeps .ara/wiki/ in sync with the x-algorithm repo.

Usage:
    python3 scripts/update_wiki.py [--repo-path PATH] [--dry-run] [--notify]

Exit codes:
    0  — already up to date, OR regenerated successfully
    1  — error (git unavailable, wiki dir missing, etc.)
    2  — stale detected in --dry-run mode (update needed but skipped)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SIG_EXTENSIONS = {".py", ".rs", ".ts", ".js", ".toml", ".md", ".json", ".lock"}

# Paths to exclude from "significant change" detection even if they match
# sig extensions (venv packages, build artefacts, etc.)
EXCLUDE_PREFIXES = (
    "phoenix/.venv/",
    "phoenix/.pytest_cache/",
    "node_modules/",
    ".git/",
)


def run(cmd: list[str], cwd: Path | None = None) -> tuple[str, int]:
    """Run a subprocess and return (stdout_text, exit_code)."""
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    return result.stdout.strip(), result.returncode


def git_head_sha(repo: Path) -> str:
    out, code = run(["git", "rev-parse", "--short", "HEAD"], cwd=repo)
    if code != 0:
        raise RuntimeError(f"git rev-parse failed: {out}")
    return out.strip()


def git_files_changed_since(repo: Path, since_commit: str) -> list[str]:
    """Return list of changed file paths since since_commit.  Falls back to
    ['<all>'] if the commit is no longer in history (rebased / force-pushed)."""
    out, code = run(["git", "diff", "--name-only", since_commit, "HEAD"], cwd=repo)
    if code != 0:
        return ["<all>"]
    return [line for line in out.splitlines() if line.strip()]


def has_significant_changes(changed_files: list[str]) -> bool:
    """Return True if any changed file is code/docs (not just lock/binary)."""
    if "<all>" in changed_files:
        return True
    for f in changed_files:
        if any(f.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
            continue
        if Path(f).suffix in SIG_EXTENSIONS:
            return True
    return False


def notify_macos(title: str, message: str) -> None:
    script = f'display notification "{message}" with title "{title}"'
    subprocess.run(["osascript", "-e", script], capture_output=True)


# ---------------------------------------------------------------------------
# Source-file discovery
# ---------------------------------------------------------------------------

TOP_LEVEL_DIRS = [
    "candidate-pipeline",
    "grox",
    "home-mixer",
    "phoenix",
    "thunder",
]

_SOURCE_GLOBS = ["*.py", "*.rs", "*.ts", "*.toml", "*.md"]


def collect_source_files(folder: Path, max_files: int = 30) -> list[Path]:
    """Return up to max_files source files from a folder (excluding venvs)."""
    found: list[Path] = []
    for pattern in _SOURCE_GLOBS:
        for p in sorted(folder.rglob(pattern)):
            # skip venv / build artefacts
            parts = set(p.parts)
            if ".venv" in parts or "__pycache__" in parts or ".pytest_cache" in parts:
                continue
            found.append(p)
            if len(found) >= max_files:
                return found
    return found


# ---------------------------------------------------------------------------
# Definition extraction (for Key Definitions sections)
# ---------------------------------------------------------------------------

_DEF_RE = re.compile(
    r"^(pub\s+(fn|struct|enum|mod|type|trait|impl)|fn |class |def |async def |"
    r"//[!/]|\"\"\")"
)


def extract_defs(path: Path, max_lines: int = 40) -> list[str]:
    """Return notable definition lines from the first max_lines of a file."""
    try:
        lines = path.read_text(errors="replace").splitlines()[:max_lines]
    except OSError:
        return []
    defs = []
    for line in lines:
        s = line.strip()
        if _DEF_RE.match(s):
            defs.append(s[:80])
    return defs


# ---------------------------------------------------------------------------
# Markdown generation (list-join style — no textwrap.dedent)
# ---------------------------------------------------------------------------

def make_folder_doc(
    folder_name: str,
    files: list[Path],
    repo_root: Path,
    commit: str,
) -> str:
    """Generate a markdown page describing a top-level folder."""
    lines: list[str] = []
    lines.append(f"# {folder_name}: Folder Guide")
    lines.append("")
    lines.append(
        f"Auto-generated from commit `{commit}`. "
        "Do not edit manually — run `scripts/update_wiki.py` to regenerate."
    )
    lines.append("")

    if not files:
        lines.append("_No source files found._")
        return "\n".join(lines) + "\n"

    # Group files by immediate sub-directory inside the folder
    groups: dict[str, list[Path]] = {}
    for f in files:
        rel = f.relative_to(repo_root / folder_name)
        key = rel.parts[0] if len(rel.parts) > 1 else "."
        groups.setdefault(key, []).append(f)

    lines.append("## Files")
    lines.append("")
    for group_key in sorted(groups):
        if group_key != ".":
            lines.append(f"### `{group_key}/`")
            lines.append("")
        for f in groups[group_key][:20]:
            rel = f.relative_to(repo_root)
            lines.append(f"- `{rel}`")
        lines.append("")

    # Key definitions from the top 4 files
    top_files = files[:4]
    all_defs: list[str] = []
    for f in top_files:
        all_defs.extend(extract_defs(f))
    if all_defs:
        lines.append("## Key Definitions")
        lines.append("")
        for d in all_defs[:20]:
            lines.append(f"- `{d}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def make_overview_doc(repo_root: Path, commit: str) -> str:
    """Generate the project overview page from README.md."""
    readme = repo_root / "README.md"
    try:
        readme_text = readme.read_text(errors="replace")
        # Take first 60 lines to avoid overwhelming the wiki
        excerpt = "\n".join(readme_text.splitlines()[:60])
    except OSError:
        excerpt = "_README.md not found._"

    lines = [
        "# x-algorithm: Project Overview",
        "",
        f"> Auto-generated from commit `{commit}`.",
        "",
        excerpt,
        "",
        f"_Wiki regenerated at {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}._",
        "",
    ]
    return "\n".join(lines) + "\n"


def make_layout_doc(repo_root: Path, commit: str) -> str:
    """Generate the repository layout page."""
    lines = [
        "# Repository Layout and Subprojects",
        "",
        f"> Auto-generated from commit `{commit}`.",
        "",
        "## Top-level Structure",
        "",
    ]
    for d in TOP_LEVEL_DIRS:
        folder = repo_root / d
        if folder.is_dir():
            sources = collect_source_files(folder, max_files=5)
            lines.append(f"### `{d}/`")
            lines.append("")
            for s in sources:
                lines.append(f"- `{s.relative_to(repo_root)}`")
            lines.append("")
    return "\n".join(lines) + "\n"


def make_repo_note(repo_root: Path, commit: str) -> str:
    """Short repo note (shown as the landing page in Ara)."""
    readme = repo_root / "README.md"
    try:
        first_section = "\n".join(readme.read_text(errors="replace").splitlines()[:20])
    except OSError:
        first_section = ""

    lines = [
        "# Repo Note",
        "",
        first_section,
        "",
        f"_Last wiki sync: commit `{commit}` at "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}._",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# index.json generation
# ---------------------------------------------------------------------------

def build_index(
    repo_root: Path,
    commit: str,
    existing_index: dict,
) -> dict:
    """Build a fresh index.json, preserving stable metadata from existing."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def doc(depth: int, doc_id: str, path: str, title: str,
             sources: list[dict], is_repo_note: bool = False,
             icon: str | None = None) -> dict:
        d: dict = {
            "depth": depth,
            "id": doc_id,
            "isRepoNote": is_repo_note,
            "path": path,
            "sources": sources[:50],  # cap source list
            "title": title,
        }
        if icon:
            d["icon"] = icon
        return d

    def readme_source() -> list[dict]:
        return [{"lineEnd": 180, "lineStart": 1, "path": "README.md"}]

    def folder_sources(folder: str, repo_root: Path) -> list[dict]:
        folder_path = repo_root / folder
        if not folder_path.is_dir():
            return []
        files = collect_source_files(folder_path, max_files=20)
        out = []
        for f in files:
            try:
                line_count = len(f.read_text(errors="replace").splitlines())
            except OSError:
                line_count = 0
            out.append({
                "lineEnd": min(line_count, 180),
                "lineStart": 1,
                "path": str(f.relative_to(repo_root)),
            })
        return out[:50]

    documents = [
        doc(0, "repo-note", "repo-note.md", "Repo Note",
            readme_source(), is_repo_note=True, icon="book"),
        doc(0, "overview", "overview.md", "x-algorithm: Project Overview",
            readme_source()),
        doc(1, "repository-layout", "repository-layout.md",
            "Repository Layout and Subprojects",
            readme_source()),
    ]

    for folder in TOP_LEVEL_DIRS:
        if (repo_root / folder).is_dir():
            documents.append(doc(
                0,
                f"folder-{folder}",
                f"folders/{folder}.md",
                f"{folder}: Folder Guide",
                folder_sources(folder, repo_root),
            ))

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
# Main regeneration logic
# ---------------------------------------------------------------------------

def regenerate(repo: Path, notify: bool, dry_run: bool) -> int:
    wiki_dir = repo / ".ara" / "wiki"
    folders_dir = wiki_dir / "folders"
    index_path = wiki_dir / "index.json"

    if not wiki_dir.exists():
        print(f"[update_wiki] ERROR: wiki directory not found: {wiki_dir}", file=sys.stderr)
        return 1

    # Load existing index
    existing_index: dict = {}
    if index_path.exists():
        try:
            existing_index = json.loads(index_path.read_text())
        except json.JSONDecodeError:
            pass

    wiki_commit = existing_index.get("commit", "")

    try:
        head_commit = git_head_sha(repo)
    except RuntimeError as e:
        print(f"[update_wiki] ERROR: {e}", file=sys.stderr)
        return 1

    print(f"[update_wiki] HEAD commit:  {head_commit}")
    print(f"[update_wiki] Wiki commit:  {wiki_commit or '(none)'}")

    # Check if update is needed
    if wiki_commit == head_commit:
        print("[update_wiki] Wiki is up to date. Nothing to do.")
        return 0

    if wiki_commit:
        changed = git_files_changed_since(repo, wiki_commit)
        significant = has_significant_changes(changed)
        print(f"[update_wiki] Changed files since wiki: {len(changed)}")
        if not significant:
            print("[update_wiki] Only lock/binary files changed — skipping regeneration.")
            return 0
    else:
        significant = True

    if dry_run:
        print("[update_wiki] --dry-run: update needed but skipping write.")
        if notify:
            notify_macos(
                "x-algorithm wiki",
                f"Wiki is stale (wiki={wiki_commit[:7] if wiki_commit else 'none'}, "
                f"HEAD={head_commit}). Run update_wiki.py to fix.",
            )
        return 2

    # Regenerate
    print(f"[update_wiki] Regenerating wiki for commit {head_commit} ...")
    folders_dir.mkdir(parents=True, exist_ok=True)

    # Write top-level pages
    (wiki_dir / "overview.md").write_text(make_overview_doc(repo, head_commit))
    (wiki_dir / "repository-layout.md").write_text(make_layout_doc(repo, head_commit))
    (wiki_dir / "repo-note.md").write_text(make_repo_note(repo, head_commit))

    # Write per-folder pages
    for folder_name in TOP_LEVEL_DIRS:
        folder_path = repo / folder_name
        if not folder_path.is_dir():
            continue
        files = collect_source_files(folder_path, max_files=30)
        doc_text = make_folder_doc(folder_name, files, repo, head_commit)
        (folders_dir / f"{folder_name}.md").write_text(doc_text)
        print(f"[update_wiki]   wrote folders/{folder_name}.md ({len(files)} sources)")

    # Write index.json
    new_index = build_index(repo, head_commit, existing_index)
    index_path.write_text(json.dumps(new_index, indent=2) + "\n")
    print(f"[update_wiki] index.json updated. {len(new_index['documents'])} documents.")

    if notify:
        notify_macos(
            "x-algorithm wiki",
            f"Wiki regenerated for commit {head_commit}.",
        )

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Keep .ara/wiki/ in sync with x-algorithm.")
    parser.add_argument(
        "--repo-path",
        default=str(Path(__file__).parent.parent),
        help="Path to the x-algorithm repo root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect staleness but do not write any files. Exit 2 if stale.",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="Send a macOS notification on stale detection or successful regeneration.",
    )
    args = parser.parse_args()

    repo = Path(args.repo_path).resolve()
    if not repo.is_dir():
        print(f"[update_wiki] ERROR: repo path not found: {repo}", file=sys.stderr)
        sys.exit(1)

    code = regenerate(repo, notify=args.notify, dry_run=args.dry_run)
    sys.exit(code)


if __name__ == "__main__":
    main()
