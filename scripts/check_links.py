"""Check relative markdown links and anchors across the repository.

Run with ``python scripts/check_links.py`` (or ``python -m scripts.check_links``).
Also usable from the repo root with no installed package.

Rules:

* Every markdown link ``[text](target)`` whose target is not a URL, ``mailto:``
  or an absolute path is resolved relative to the file that contains it.
* The file part must exist on disk (a directory is fine, a missing file is an
  error).
* If the target has a ``#anchor`` part, the anchor must match a heading slug in
  the target markdown file (GitHub-style: lowercase, punctuation dropped, spaces
  to hyphens; duplicates get ``-1``, ``-2`` ...). Anchors in non-markdown files
  are ignored.
* Links inside fenced code blocks (``` or ~~~) and inline code spans are skipped.

Exit code 0 when every link resolves, 1 otherwise (each problem is printed as
``path:line: message``).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]

# Directories that never contain documentation we ship.
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
    ".eggs",
    "htmlcov",
}

LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(([^()\s]+(?:\s+[^()]*)?)\)")
CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HTML_ANCHOR_RE = re.compile(r"""(?:name|id)\s*=\s*["']([^"']+)["']""")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


def slugify(text: str) -> str:
    """GitHub-style heading anchor."""
    text = text.strip().lower()
    # keep letters, digits, spaces, hyphens, underscores; drop other punctuation
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    text = text.replace(" ", "-")
    return text


def _strip_inline_markup(text: str) -> str:
    # remove inline code and link syntax inside a heading so slugs match GitHub
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text


def anchors_for(path: Path) -> set[str]:
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    fence: str | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)[0] * 3
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is not None:
            continue
        m = HEADING_RE.match(line)
        if m:
            base = slugify(_strip_inline_markup(m.group(2)))
            count = seen.get(base, 0)
            anchors.add(base if count == 0 else f"{base}-{count}")
            seen[base] = count + 1
        for html_id in HTML_ANCHOR_RE.findall(line):
            anchors.add(html_id)
    return anchors


def _iter_markdown(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            if name.lower().endswith(".md"):
                yield Path(dirpath) / name


def _strip_code_spans(line: str) -> str:
    """Blank out inline code spans (handles multi-backtick spans)."""
    out: list[str] = []
    i = 0
    while i < len(line):
        if line[i] == "`":
            j = i
            while j < len(line) and line[j] == "`":
                j += 1
            ticks = line[i:j]
            close = line.find(ticks, j)
            if close != -1:
                i = close + len(ticks)
                continue
        out.append(line[i])
        i += 1
    return "".join(out)


def iter_links(path: Path) -> Iterable[tuple[int, str]]:
    """Yield ``(line_number, target)`` for every markdown link outside code."""
    text = path.read_text(encoding="utf-8", errors="replace")
    fence: str | None = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)[0] * 3
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is not None:
            continue
        # drop inline code spans so `[x](y)` examples are not treated as links
        cleaned = _strip_code_spans(line)
        for m in LINK_RE.finditer(cleaned):
            target = m.group(1).strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            yield lineno, target


def check(root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}

    def anchors(path: Path) -> set[str]:
        if path not in anchor_cache:
            anchor_cache[path] = anchors_for(path)
        return anchor_cache[path]

    for md in _iter_markdown(root):
        rel = md.relative_to(root).as_posix()
        for lineno, target in iter_links(md):
            if not target or SCHEME_RE.match(target) or target.startswith("/"):
                continue
            if target.startswith("#"):
                anchor = target[1:]
                if anchor and anchor not in anchors(md):
                    problems.append(f"{rel}:{lineno}: anchor #{anchor} not found in this file")
                continue
            path_part, _, anchor = target.partition("#")
            # strip a :line suffix some editors use (docs/foo.md:12)
            path_part = re.sub(r":\d+$", "", path_part)
            resolved = (md.parent / path_part).resolve()
            try:
                resolved.relative_to(root.resolve())
            except ValueError:
                pass  # link to a file outside the repo is still resolved on disk
            if not resolved.exists():
                problems.append(f"{rel}:{lineno}: link target does not exist: {target}")
                continue
            if anchor and resolved.suffix.lower() == ".md":
                if anchor not in anchors(resolved):
                    problems.append(
                        f"{rel}:{lineno}: anchor #{anchor} not found in {path_part}"
                    )
    return problems


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else ROOT
    problems = check(root)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} broken link(s)", file=sys.stderr)
        return 1
    count = sum(1 for _ in _iter_markdown(root))
    print(f"OK: {count} markdown files checked, all relative links and anchors resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
