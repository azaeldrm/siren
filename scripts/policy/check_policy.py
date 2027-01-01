#!/usr/bin/env python3
"""Repository policy checker entrypoint for siren (zero external dependencies).

Runs rule modules under scripts/policy/:
  - hygiene:  forbidden-files, no-ggml-or-cpp, forbidden-licences, forbidden-words,
              gradle-no-daemon, gradle-wrapper-pin, dsp-notices, agent-files, ignore-files, single-homes
  - safety:   cargo-lock-only-siren, no-env-reads-in-library, unsafe-policy
  - abi:      allowed-dlopen-only, c-abi, c-abi-types
  - registry: single-pin-home, family-isolation, no-cross-family-deps, model-catalog
  - dsp:      dsp-lib-name, dsp-exports, dsp-wire-match, dsp-provenance

Each violation is printed as:
    <rule_id>: <relpath>: <detail>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy import abi, catalog, dsp, hygiene, registry, safety
from scripts.policy.repo import (
    Violation,
    analyze_rust_file,
    collect_files,
    is_policy_self,
    read_text_if_text,
)

ALL_RULE_IDS: tuple[str, ...] = (
    *hygiene.RULES,
    *safety.RULES,
    *abi.RULES,
    *registry.RULES,
    *catalog.RULES,
    *dsp.RULES,
)


def check_repo(root: Path, tracked_only: bool = False) -> tuple[list[Violation], int]:
    root = root.resolve()
    files, tracked, symlinks = collect_files(root, tracked_only=tracked_only)
    violations: list[Violation] = []
    cache: dict[str, str | None] = {}

    for rel in files:
        cache[rel] = read_text_if_text(root / rel)

    hygiene.check_forbidden_files(files, tracked, violations)
    hygiene.check_no_ggml_or_cpp_paths(files, violations)
    hygiene.check_agent_files(root, files, symlinks, violations)
    hygiene.check_ignore_files(root, files, tracked, violations, cache=cache)
    hygiene.check_single_homes(root, files, violations, cache=cache)
    hygiene.check_gradle_wrapper_pin(root, files, violations, cache=cache)
    safety.check_cargo_lock_only_siren(root, violations)
    pins = hygiene.check_pins_licences(root, violations)

    for rel in files:
        if is_policy_self(rel):
            continue
        text = cache[rel]
        if text is None:
            continue
        lines = text.splitlines()
        hygiene.check_file_contents(rel, text, lines, violations)
        registry.check_file_contents(rel, lines, violations, text=text)
        analysis = analyze_rust_file(rel, text)
        if analysis is not None:
            abi.check_allowed_dlopen_only(rel, analysis, violations)
            safety.check_rust_safety(rel, lines, analysis, violations)

    hygiene.check_dsp_notices(root, files, pins, violations, cache=cache)
    catalog.check_catalog(root, violations)
    abi.check_c_abi(root, violations)
    dsp.check_dsp(root, files, violations, cache=cache)
    return sorted(set(violations)), len(files)


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Check siren repository policy invariants.")
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root directory to scan (default: inferred from script path).",
    )
    parser.add_argument(
        "--tracked-only",
        action="store_true",
        help="When git is available, scan only tracked files.",
    )
    args = parser.parse_args(argv)

    if not args.root.is_dir():
        print(f"error: root directory does not exist: {args.root}", file=sys.stderr)
        return 2

    violations, count = check_repo(args.root, tracked_only=args.tracked_only)
    if violations:
        for v in violations:
            print(v.format())
        print(f"FAIL: {len(violations)} policy violation(s) in {count} file(s)")
        return 1

    print(f"OK: policy checks passed ({count} file(s) scanned)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
