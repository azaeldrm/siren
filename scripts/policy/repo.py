"""Shared repository context, file collection, and Rust text helpers."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIRS_NO_GIT = frozenset(
    {
        ".git",
        ".local",
        ".toolchain",
        "build",
        "target",
        "__pycache__",
        ".gradle",
        ".cxx",
    }
)

POLICY_EXPLANATION_RE = re.compile(
    r"\b(?:no|never|without|forbid(?:den|s)?|prohibit(?:ed|s)?|"
    r"ban(?:ned|s)?|exclud(?:ed|es|ing)?|disallow(?:ed|s)?|"
    r"must\s+not|do\s+not|cannot)\b",
    re.IGNORECASE,
)
EXPLANATION_DOCS = frozenset({"AGENTS.md", "README.md", "LICENSES.md", "NOTICE"})
EXPLANATION_DOCS_TAGGER = frozenset({"AGENTS.md", "LICENSES.md", "NOTICE"})

RUST_CRATE_SRC_RE = re.compile(r"^crates/([^/]+)/src/(.+\.rs)$")

_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:all\s*\(\s*)?test\b[^)]*\)?\s*\)\s*\]")
_TEST_ITEM_HEADER_RE = re.compile(r"\b(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?(?:mod|fn)\b")


@dataclass(frozen=True, order=True)
class Violation:
    rule_id: str
    relpath: str
    detail: str

    def format(self) -> str:
        return f"{self.rule_id}: {self.relpath}: {self.detail}"


@dataclass(frozen=True)
class RustAnalysis:
    crate_name: str
    code_masked: str
    code_lines: list[str]
    string_literals: list[tuple[int, str]]
    test_lines: set[int]


def is_policy_self(rel: str) -> bool:
    return rel.startswith("scripts/policy/")


def _is_excluded_dir_no_git(name: str) -> bool:
    return name in EXCLUDED_DIRS_NO_GIT or fnmatch.fnmatch(name, "build-*")


def _git_available(root: Path) -> bool:
    return (root / ".git").exists()


def _run_git(root: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def collect_files(root: Path, tracked_only: bool) -> tuple[list[str], list[str], set[str]]:
    """Return (files_to_scan, tracked_files_when_git_available, symlink_paths)."""
    tracked: list[str] = []
    symlinks: set[str] = set()
    if _git_available(root):
        ls_stage = _run_git(root, ["ls-files", "-z", "-s"])
        if ls_stage is not None:
            for entry in ls_stage.split("\0"):
                if not entry:
                    continue
                meta, sep, path = entry.partition("\t")
                if not sep:
                    continue
                tracked.append(path)
                if meta.split(" ", 1)[0] == "120000":
                    symlinks.add(path)
            tracked = sorted(set(tracked))
            if tracked_only:
                chosen = tracked
            else:
                ls_all = _run_git(
                    root,
                    ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                )
                chosen = sorted({e for e in ls_all.split("\0") if e}) if ls_all is not None else tracked
            existing: list[str] = []
            for rel in chosen:
                full = root / rel
                if full.is_symlink():
                    symlinks.add(rel)
                elif full.is_file():
                    existing.append(rel)
            return existing, tracked, symlinks

    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        kept_dirs: list[str] = []
        base = Path(dirpath)
        for d in sorted(dirnames):
            if _is_excluded_dir_no_git(d):
                continue
            full_d = base / d
            if full_d.is_symlink():
                symlinks.add(full_d.relative_to(root).as_posix())
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            full = base / fname
            rel = full.relative_to(root).as_posix()
            if full.is_symlink():
                symlinks.add(rel)
            elif full.is_file():
                files.append(rel)
    return sorted(set(files)), tracked, symlinks


def _glob_to_regex(pattern: str) -> str:
    """Translate a single gitignore glob pattern (no trailing slash) into regex."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                stuff = pattern[i + 1 : j].replace("\\", "\\\\")
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                out.append(f"[{stuff}]")
                i = j + 1
        elif c == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def _compile_ignore_rules(text: str) -> list[tuple[bool, re.Pattern[str]]]:
    rules: list[tuple[bool, re.Pattern[str]]] = []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if not line:
            continue
        if line.startswith("#"):
            continue
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        elif line.startswith("\\#") or line.startswith("\\!"):
            line = line[1:]
        # Trim unescaped trailing spaces
        while line.endswith(" ") and not line.endswith("\\ "):
            line = line[:-1]
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line[:-1]
        if not line:
            continue
        anchored = line.startswith("/") or ("/" in line)
        if line.startswith("/"):
            line = line[1:]
        body = _glob_to_regex(line)
        prefix = "^" if anchored else "(?:^|/)"
        suffix = "/.+" if dir_only else "(?:/.*)?$"
        rules.append((negated, re.compile(prefix + body + suffix)))
    return rules


def filter_ignored(ignore_text: str, paths: Iterable[str]) -> list[str]:
    """Return paths ignored by gitignore-style rules (last matching rule wins)."""
    rules = _compile_ignore_rules(ignore_text)
    if not rules:
        return []
    matched: list[str] = []
    for path in paths:
        is_ignored = False
        for negated, pat in rules:
            if pat.search(path):
                is_ignored = not negated
        if is_ignored:
            matched.append(path)
    return matched


def read_text_if_text(path: Path) -> str | None:
    """Read UTF-8 text from path, returning None for binary files."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data:
        return None
    return data.decode("utf-8", errors="replace")


def read_text_cached(root: Path, rel: str, cache: dict[str, str | None]) -> str | None:
    if rel not in cache:
        cache[rel] = read_text_if_text(root / rel)
    return cache[rel]


def logical_lines(text: str) -> Iterable[tuple[int, str]]:
    """Yield (1-based start line number, logical line with backslash continuations joined)."""
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        start = i + 1
        buf = lines[i]
        while buf.endswith("\\") and i + 1 < n:
            i += 1
            buf = buf[:-1] + " " + lines[i].lstrip()
        yield start, buf
        i += 1


def mask_rust_text(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Return (code_only_text, string_literals_with_1based_line).

    Replaces comments and string/char literals with spaces while preserving
    newlines so line numbers stay exact. Extracts string literal contents.
    """
    out: list[str] = []
    strings: list[tuple[int, str]] = []
    n = len(text)
    i = 0
    line = 1

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment (nested in Rust)
        if ch == "/" and nxt == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                c = text[i]
                nc = text[i + 1] if i + 1 < n else ""
                if c == "/" and nc == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c == "*" and nc == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    if c == "\n":
                        out.append("\n")
                        line += 1
                    else:
                        out.append(" ")
                    i += 1
            continue

        # Raw string literal: r"..." / r#"..."# / br"..." / br#"..."#
        raw_start = -1
        if ch == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            raw_start = i + 1
        elif (
            ch == "b"
            and nxt == "r"
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            raw_start = i + 2
        if raw_start != -1:
            j = raw_start
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                start_line = line
                out.append(" " * (j - i + 1))
                i = j + 1
                close_seq = '"' + ("#" * hashes)
                end_pos = text.find(close_seq, i)
                if end_pos == -1:
                    end_pos = n
                lit = text[i:end_pos]
                strings.append((start_line, lit))
                for c in lit:
                    if c == "\n":
                        out.append("\n")
                        line += 1
                    else:
                        out.append(" ")
                if end_pos < n:
                    out.append(" " * len(close_seq))
                    i = end_pos + len(close_seq)
                else:
                    i = n
                continue

        # Normal string literal: "..." or b"..." or c"..."
        str_quote = False
        prefix_len = 0
        if ch == '"':
            str_quote = True
        elif (
            ch in ("b", "c")
            and nxt == '"'
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            str_quote = True
            prefix_len = 1
        if str_quote:
            start_line = line
            out.append(" " * (prefix_len + 1))
            i += prefix_len + 1
            buf: list[str] = []
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nc = text[i + 1]
                    buf.append(c)
                    buf.append(nc)
                    out.append(" ")
                    if nc == "\n":
                        out.append("\n")
                        line += 1
                    else:
                        out.append(" ")
                    i += 2
                    continue
                if c == '"':
                    out.append(" ")
                    i += 1
                    break
                buf.append(c)
                if c == "\n":
                    out.append("\n")
                    line += 1
                else:
                    out.append(" ")
                i += 1
            strings.append((start_line, "".join(buf)))
            continue

        # Char literal (distinguished from lifetime tokens like 'a)
        if ch == "'":
            if i + 2 < n and text[i + 1] != "\\" and text[i + 2] == "'":
                out.append("   ")
                i += 3
                continue
            if i + 3 < n and text[i + 1] == "\\":
                end_q = text.find("'", i + 2)
                if end_q != -1 and end_q - i <= 10 and "\n" not in text[i:end_q]:
                    out.append(" " * (end_q - i + 1))
                    i = end_q + 1
                    continue

        if ch == "\n":
            out.append("\n")
            line += 1
        else:
            out.append(ch)
        i += 1

    return "".join(out), strings


def strip_cfg_test_ranges(code_masked: str) -> set[int]:
    """Return set of 1-based line numbers inside #[cfg(test)] items."""
    lines = code_masked.splitlines(keepends=True)
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)

    def _offset_to_line(off: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= off:
                lo = mid + 1
            else:
                hi = mid - 1
        return hi + 1

    test_lines: set[int] = set()
    n = len(code_masked)
    for m in _CFG_TEST_RE.finditer(code_masked):
        idx = m.end()
        while idx < n:
            while idx < n and code_masked[idx].isspace():
                idx += 1
            if idx < n and code_masked[idx] == "#":
                b = code_masked.find("[", idx)
                if b == -1:
                    break
                depth = 1
                j = b + 1
                while j < n and depth > 0:
                    if code_masked[j] == "[":
                        depth += 1
                    elif code_masked[j] == "]":
                        depth -= 1
                    j += 1
                idx = j
                continue
            break

        hm = _TEST_ITEM_HEADER_RE.match(code_masked, idx)
        if hm is None:
            continue
        brace_open = code_masked.find("{", hm.end())
        semi = code_masked.find(";", hm.end())
        if brace_open == -1 or (semi != -1 and semi < brace_open):
            continue
        depth = 1
        j = brace_open + 1
        while j < n and depth > 0:
            c = code_masked[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            j += 1
        start_ln = _offset_to_line(m.start())
        end_ln = _offset_to_line(max(j - 1, brace_open))
        for ln_no in range(start_ln, end_ln + 1):
            test_lines.add(ln_no)
    return test_lines


def analyze_rust_file(rel: str, text: str) -> RustAnalysis | None:
    """Analyze a Rust source file under crates/<name>/src/ once for all rules."""
    m_rs = RUST_CRATE_SRC_RE.match(rel)
    if m_rs is None:
        return None
    code_masked, string_literals = mask_rust_text(text)
    return RustAnalysis(
        crate_name=m_rs.group(1),
        code_masked=code_masked,
        code_lines=code_masked.splitlines(),
        string_literals=string_literals,
        test_lines=strip_cfg_test_ranges(code_masked),
    )
