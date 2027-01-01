#!/usr/bin/env python3
"""Integration tests, CLI smoke tests, and rule-coverage meta-test."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy import test_abi, test_dsp, test_hygiene, test_registry, test_safety
from scripts.policy.check_policy import ALL_RULE_IDS, check_repo, main
from scripts.policy.fixture import CAUGHT_RULES, PolicyTestCase, run_checker_cli, write

RULE_TEST_MODULES = (test_hygiene, test_safety, test_abi, test_registry, test_dsp)


class PolicyIntegrationTests(PolicyTestCase):
    def test_clean_synthetic_workspace_passes(self) -> None:
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))

    def test_excluded_dirs_ignored_without_git(self) -> None:
        write(self.root, "build/libfoo.so", b"\x00ELF")
        write(self.root, "target/debug/libfoo.so", b"\x00ELF")
        write(self.root, "build-host/out.gguf", b"GGUF")
        write(self.root, ".local/scratch.wav", b"RIFF")
        write(self.root, ".toolchain/tool.so", b"\x00ELF")
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))

    def test_cli_exit_codes(self) -> None:
        buf = io.StringIO()
        saved_stdout = sys.stdout
        saved_stderr = sys.stderr
        try:
            sys.stdout = buf
            sys.stderr = buf
            self.assertEqual(main(["--root", str(self.root)]), 0)
            self.assertEqual(main(["--root", str(self.root / "does-not-exist")]), 2)
        finally:
            sys.stdout = saved_stdout
            sys.stderr = saved_stderr

        write(self.root, "crates/siren-cpu/src/bad.rs", "// port from ggml\n")
        res_fail = run_checker_cli(self.root)
        self.assertEqual(res_fail.returncode, 1, f"{res_fail.stdout}\n{res_fail.stderr}")
        self.assertIn("no-ggml-or-cpp:", res_fail.stdout)


class PolicyMetaTests(unittest.TestCase):
    def test_every_rule_has_a_passing_violation_test(self) -> None:
        CAUGHT_RULES.clear()
        loader = unittest.defaultTestLoader
        suite = unittest.TestSuite()
        for mod in RULE_TEST_MODULES:
            suite.addTests(loader.loadTestsFromModule(mod))

        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
        self.assertTrue(
            result.wasSuccessful(),
            f"rule test suite failed:\n{stream.getvalue()}",
        )

        expected = set(ALL_RULE_IDS)
        self.assertTrue(expected, "ALL_RULE_IDS must not be empty")
        missing = sorted(expected - CAUGHT_RULES)
        extra = sorted(CAUGHT_RULES - expected)
        self.assertEqual(
            missing,
            [],
            f"policy rule(s) missing a test that breaks and catches them: {missing}",
        )
        self.assertEqual(
            extra,
            [],
            f"test(s) asserted rule(s) not listed in ALL_RULE_IDS: {extra}",
        )


if __name__ == "__main__":
    unittest.main()
