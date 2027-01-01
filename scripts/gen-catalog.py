#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate Kotlin catalog definitions for android-models from models/catalog.json.

Usage:
  scripts/gen-catalog.py [--root <repo>] [--check]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.policy.catalog import GENERATED_CATALOG_REL, render_catalog_kotlin


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate Kotlin catalog from models/catalog.json.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if generated Kotlin catalog is missing or stale.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_path = root / GENERATED_CATALOG_REL
    expected = render_catalog_kotlin(root)

    if args.check:
        if not out_path.is_file():
            print(f"FAIL: missing generated catalog: {GENERATED_CATALOG_REL}", file=sys.stderr)
            return 1
        actual = out_path.read_text(encoding="utf-8")
        if actual != expected:
            print(
                f"FAIL: {GENERATED_CATALOG_REL} is stale; regenerate with scripts/gen-catalog.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {GENERATED_CATALOG_REL} is up to date")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(expected, encoding="utf-8")
    print(f"Generated {GENERATED_CATALOG_REL} ({len(expected)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
