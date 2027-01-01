#!/usr/bin/env python3
"""Tests for scripts/policy/safety.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy.fixture import PolicyTestCase, write


class SafetyPolicyTests(PolicyTestCase):
    # Rule: cargo-lock-only-siren
    def test_cargo_lock_rejects_external_source(self) -> None:
        lock = self.root / "Cargo.lock"
        lock.write_text(
            lock.read_text(encoding="utf-8")
            + '\n[[package]]\nname = "serde"\nversion = "1.0.0"\n'
            + 'source = "registry+https://github.com/rust-lang/crates.io-index"\n',
            encoding="utf-8",
        )
        self.assertRuleViolation("cargo-lock-only-siren", "Cargo.lock")

    def test_cargo_lock_rejects_non_workspace_crate_without_source(self) -> None:
        lock = self.root / "Cargo.lock"
        lock.write_text(
            lock.read_text(encoding="utf-8")
            + '\n[[package]]\nname = "evil-local"\nversion = "0.1.0"\n',
            encoding="utf-8",
        )
        self.assertRuleViolation("cargo-lock-only-siren", "Cargo.lock")

    def test_cargo_lock_rejects_missing_workspace_member(self) -> None:
        lock = self.root / "Cargo.lock"
        text = lock.read_text(encoding="utf-8").replace(
            '[[package]]\nname = "siren-abi"\nversion = "0.1.0"\n', ""
        )
        lock.write_text(text, encoding="utf-8")
        self.assertRuleViolation("cargo-lock-only-siren", "Cargo.lock")

    def test_cargo_toml_rejects_non_siren_member(self) -> None:
        toml = self.root / "Cargo.toml"
        toml.write_text(
            toml.read_text(encoding="utf-8").replace("crates/siren-abi", "crates/other"),
            encoding="utf-8",
        )
        self.assertRuleViolation("cargo-lock-only-siren", "Cargo.toml")

    # Rule: no-env-reads-in-library
    def test_no_env_read_in_library_crate(self) -> None:
        write(
            self.root,
            "crates/siren-core/src/cfg.rs",
            'pub fn f() { let _ = std::env::var("FOO"); }\n',
        )
        self.assertRuleViolation("no-env-reads-in-library", "crates/siren-core/src/cfg.rs")

    def test_no_env_read_in_hexagon_without_marker(self) -> None:
        write(
            self.root,
            "crates/siren-hexagon/src/bad.rs",
            'pub fn f() { let _ = std::env::var("ADSP_LIBRARY_PATH"); }\n',
        )
        self.assertRuleViolation("no-env-reads-in-library", "crates/siren-hexagon/src/bad.rs")

    def test_no_env_read_allow_marker_rejected_outside_hexagon(self) -> None:
        write(
            self.root,
            "crates/siren-cpu/src/bad.rs",
            'pub fn f() { let _ = std::env::var("X"); // policy-allow: fastrpc-env-interop\n}\n',
        )
        self.assertRuleViolation("no-env-reads-in-library", "crates/siren-cpu/src/bad.rs")

    # Rule: unsafe-policy
    def test_unsafe_forbidden_in_engine(self) -> None:
        write(
            self.root,
            "crates/siren-engine/src/bad.rs",
            "pub fn f() {\n    // SAFETY: still forbidden in engine\n    unsafe {}\n}\n",
        )
        self.assertRuleViolation("unsafe-policy", "crates/siren-engine/src/bad.rs")

    def test_unsafe_forbidden_in_families(self) -> None:
        write(
            self.root,
            "crates/siren-families/src/kokoro/bad.rs",
            "pub unsafe fn f() {}\n",
        )
        self.assertRuleViolation("unsafe-policy", "crates/siren-families/src/kokoro/bad.rs")

    def test_unsafe_missing_safety_comment(self) -> None:
        write(
            self.root,
            "crates/siren-cpu/src/bad.rs",
            "pub fn f() {\n    // not a safety justification\n    // line 2\n    // line 3\n    unsafe {}\n}\n",
        )
        self.assertRuleViolation("unsafe-policy", "crates/siren-cpu/src/bad.rs")


if __name__ == "__main__":
    unittest.main()
