"""Safety rules: zero external Cargo deps, no library env reads, unsafe policy."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import tomllib

from .repo import RustAnalysis, Violation, read_text_if_text

RULE_CARGO_LOCK_ONLY_SIREN = "cargo-lock-only-siren"
RULE_NO_ENV_READS = "no-env-reads-in-library"
RULE_UNSAFE_POLICY = "unsafe-policy"

RULES = (
    RULE_CARGO_LOCK_ONLY_SIREN,
    RULE_NO_ENV_READS,
    RULE_UNSAFE_POLICY,
)

ENV_READ_RUST_RE = re.compile(
    r"\bstd::env::(?:var|var_os|vars|vars_os)\b"
    r"|\benv::(?:var|var_os|vars|vars_os)\b"
    r"|\b(?:secure_)?getenv\s*\("
    r"|\benviron\b"
)
FASTRPC_ENV_ALLOW_MARKER = "policy-allow: fastrpc-env-interop"

UNSAFE_TOKEN_RE = re.compile(
    r"\bunsafe\s*\{"
    r"|\bunsafe\s+(?:async\s+)?fn\b"
    r"|\bunsafe\s+impl\b"
    r"|\bunsafe\s+trait\b"
    r"|\bunsafe\s+extern\b"
    r"|#\s*\[\s*unsafe\s*\("
)
SAFETY_COMMENT_RE = re.compile(r"//\s*SAFETY:")


def _has_safety_comment(lines: list[str], target_line_1based: int) -> bool:
    """True if '// SAFETY:' appears on target line or within 3 preceding non-blank lines."""
    if SAFETY_COMMENT_RE.search(lines[target_line_1based - 1]):
        return True
    checked = 0
    idx = target_line_1based - 2
    while idx >= 0 and checked < 3:
        stripped = lines[idx].strip()
        if not stripped:
            idx -= 1
            continue
        if SAFETY_COMMENT_RE.search(stripped):
            return True
        checked += 1
        idx -= 1
    return False


def check_cargo_lock_only_siren(root: Path, violations: list[Violation]) -> None:
    cargo_toml_path = root / "Cargo.toml"
    cargo_lock_path = root / "Cargo.lock"

    if not cargo_toml_path.is_file() and not cargo_lock_path.is_file():
        return

    expected_crate_names: set[str] = set()

    if cargo_toml_path.is_file():
        try:
            with cargo_toml_path.open("rb") as f:
                manifest = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.toml", f"invalid TOML: {exc}"))
            return
        ws = manifest.get("workspace")
        if not isinstance(ws, dict):
            violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.toml", "missing [workspace] table"))
            return
        members = ws.get("members")
        if not isinstance(members, list) or not members:
            violations.append(
                Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.toml", "workspace.members must be a non-empty list")
            )
            return

        for member in members:
            if not isinstance(member, str) or not re.match(r"^crates/siren-[a-z0-9_-]+$", member):
                violations.append(
                    Violation(
                        RULE_CARGO_LOCK_ONLY_SIREN,
                        "Cargo.toml",
                        f"workspace member '{member}' must match 'crates/siren-*'",
                    )
                )
                continue
            member_toml = root / member / "Cargo.toml"
            if member_toml.is_file():
                try:
                    with member_toml.open("rb") as f:
                        member_data = tomllib.load(f)
                    pkg_name = member_data.get("package", {}).get("name")
                    if isinstance(pkg_name, str) and pkg_name.startswith("siren-"):
                        expected_crate_names.add(pkg_name)
                    else:
                        violations.append(
                            Violation(
                                RULE_CARGO_LOCK_ONLY_SIREN,
                                f"{member}/Cargo.toml",
                                f"package name '{pkg_name}' must start with 'siren-'",
                            )
                        )
                except (OSError, tomllib.TOMLDecodeError) as exc:
                    violations.append(
                        Violation(RULE_CARGO_LOCK_ONLY_SIREN, f"{member}/Cargo.toml", f"invalid TOML: {exc}")
                    )
            else:
                expected_crate_names.add(PurePosixPath(member).name)

    if not cargo_lock_path.is_file():
        violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", "Cargo.lock is missing"))
        return

    lock_text = read_text_if_text(cargo_lock_path)
    if lock_text is None:
        violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", "Cargo.lock is not valid text"))
        return

    for idx, line in enumerate(lock_text.splitlines(), start=1):
        if re.match(r"^\s*source\s*=", line):
            violations.append(
                Violation(
                    RULE_CARGO_LOCK_ONLY_SIREN,
                    "Cargo.lock",
                    f"line {idx}: external dependency 'source =' is forbidden",
                )
            )

    try:
        lock_data = tomllib.loads(lock_text)
    except tomllib.TOMLDecodeError as exc:
        violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", f"invalid TOML: {exc}"))
        return

    packages = lock_data.get("package", [])
    if not isinstance(packages, list):
        violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", "invalid [[package]] table"))
        return

    lock_names: set[str] = set()
    for pkg in packages:
        if not isinstance(pkg, dict):
            continue
        name = pkg.get("name")
        if not isinstance(name, str):
            violations.append(Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", "package entry missing name"))
            continue
        lock_names.add(name)
        if expected_crate_names and name not in expected_crate_names:
            violations.append(
                Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", f"package '{name}' is not a workspace crate")
            )
        elif not expected_crate_names and not name.startswith("siren-"):
            violations.append(
                Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", f"package '{name}' is not a siren-* crate")
            )
        if "source" in pkg:
            violations.append(
                Violation(RULE_CARGO_LOCK_ONLY_SIREN, "Cargo.lock", f"package '{name}' must not have a 'source' field")
            )

    for missing in sorted(expected_crate_names - lock_names):
        violations.append(
            Violation(
                RULE_CARGO_LOCK_ONLY_SIREN,
                "Cargo.lock",
                f"workspace crate '{missing}' is missing from Cargo.lock",
            )
        )


def check_rust_safety(
    rel: str,
    lines: list[str],
    analysis: RustAnalysis,
    violations: list[Violation],
) -> None:
    crate_name = analysis.crate_name

    # Rule: no-env-reads-in-library
    is_cli_bin = rel.startswith("crates/siren-abi/src/bin/")
    is_build_rs = PurePosixPath(rel).name == "build.rs"
    if not is_cli_bin and not is_build_rs:
        for idx, masked_line in enumerate(analysis.code_lines, start=1):
            if idx in analysis.test_lines:
                continue
            if ENV_READ_RUST_RE.search(masked_line):
                raw_line = lines[idx - 1]
                if crate_name == "siren-hexagon" and FASTRPC_ENV_ALLOW_MARKER in raw_line:
                    continue
                violations.append(
                    Violation(
                        RULE_NO_ENV_READS,
                        rel,
                        f"line {idx}: forbidden environment variable read in library crate",
                    )
                )

    # Rule: unsafe-policy
    forbid_all_unsafe = crate_name in ("siren-engine", "siren-families")
    for idx, masked_line in enumerate(analysis.code_lines, start=1):
        for _m in UNSAFE_TOKEN_RE.finditer(masked_line):
            if forbid_all_unsafe:
                violations.append(
                    Violation(
                        RULE_UNSAFE_POLICY,
                        rel,
                        f"line {idx}: unsafe is forbidden in crates/{crate_name}/src/",
                    )
                )
            elif not _has_safety_comment(lines, idx):
                violations.append(
                    Violation(
                        RULE_UNSAFE_POLICY,
                        rel,
                        f"line {idx}: unsafe missing '// SAFETY:' comment within 3 preceding non-blank lines",
                    )
                )
