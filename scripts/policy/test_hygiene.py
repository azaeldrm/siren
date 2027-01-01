#!/usr/bin/env python3
"""Tests for scripts/policy/hygiene.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy.check_policy import check_repo
from scripts.policy.fixture import PolicyTestCase, init_git_repo, write


class HygienePolicyTests(PolicyTestCase):
    # Rule: forbidden-files
    def test_forbidden_filename_tagger_json(self) -> None:
        write(self.root, "models/tagger.json", "{}\n")
        self.assertRuleViolation("forbidden-files", "models/tagger.json")

    def test_forbidden_filename_libcdsprpc(self) -> None:
        write(self.root, "app/libcdsprpc.so", b"\x7fELF")
        self.assertRuleViolation("forbidden-files", "app/libcdsprpc.so")

    def test_forbidden_hmx_utils_wrong_path(self) -> None:
        write(self.root, "dsp/hmx-utils.h", "// wrong path\n")
        self.assertRuleViolation("forbidden-files", "dsp/hmx-utils.h")

    def test_forbidden_path_hexagon_sdk(self) -> None:
        write(self.root, "deps/Hexagon_SDK/header.h", "// bad\n")
        self.assertRuleViolation("forbidden-files", "deps/Hexagon_SDK/header.h")

    def test_forbidden_extension_gguf(self) -> None:
        write(self.root, "assets/model.gguf", b"GGUF")
        self.assertRuleViolation("forbidden-files", "assets/model.gguf")

    def test_forbidden_tracked_file_under_local(self) -> None:
        init_git_repo(self.root)
        write(self.root, ".local/note.txt", "tracked\n")
        subprocess.run(["git", "add", "-f", ".local/note.txt"], cwd=str(self.root), check=True)
        self.assertRuleViolation("forbidden-files", ".local/note.txt", tracked_only=True)

    # Rule: no-ggml-or-cpp
    def test_no_cpp_source_file(self) -> None:
        write(self.root, "crates/siren-core/src/legacy.cpp", "int x;\n")
        self.assertRuleViolation("no-ggml-or-cpp", "crates/siren-core/src/legacy.cpp")

    def test_no_cmake_file(self) -> None:
        write(self.root, "CMakeLists.txt", "cmake_minimum_required(VERSION 3.22)\n")
        self.assertRuleViolation("no-ggml-or-cpp", "CMakeLists.txt")

    def test_no_patch_file(self) -> None:
        write(self.root, "patches/0001.patch", "--- a/x\n+++ b/x\n")
        self.assertRuleViolation("no-ggml-or-cpp", "patches/0001.patch")

    def test_no_ggml_reference_in_code(self) -> None:
        write(self.root, "crates/siren-cpu/src/bad.rs", "// port from ggml\n")
        self.assertRuleViolation("no-ggml-or-cpp", "crates/siren-cpu/src/bad.rs")

    def test_no_llama_cpp_reference_in_docs(self) -> None:
        write(self.root, "docs/notes.md", "Built with llama.cpp backend.\n")
        self.assertRuleViolation("no-ggml-or-cpp", "docs/notes.md")

    def test_gguf_tokenizer_key_allowed_only_in_tokenizer_bpe(self) -> None:
        write(
            self.root,
            "crates/siren-core/src/tokenizer_bpe.rs",
            'const KEY_TOKENS: &str = "tokenizer.ggml.tokens";\n',
        )
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [])

    def test_gguf_tokenizer_bpe_rejects_other_ggml_mentions(self) -> None:
        for snippet in (
            "// ported from ggml\n",
            '// "tokenizer.ggml.tokens"\n',
            'const KEY_TOKENS: &str = "tokenizer.ggml.tokens"; // from ggml\n',
            'const KEY_SECRET: &str = "tokenizer.ggml.secret";\n',
        ):
            with self.subTest(snippet=snippet):
                write(self.root, "crates/siren-core/src/tokenizer_bpe.rs", snippet)
                self.assertRuleViolation("no-ggml-or-cpp", "crates/siren-core/src/tokenizer_bpe.rs")

    def test_gguf_tokenizer_key_rejected_outside_tokenizer_bpe(self) -> None:
        write(
            self.root,
            "crates/siren-cpu/src/bad.rs",
            'const KEY_TOKENS: &str = "tokenizer.ggml.tokens";\n',
        )
        self.assertRuleViolation("no-ggml-or-cpp", "crates/siren-cpu/src/bad.rs")

    def test_catalog_rejects_every_ggml_url(self) -> None:
        bad_urls = (
            "https://huggingface.co/ggml-org/Soprano-1.1-80M-GGUF/resolve/29f9f7b1871033ff9f35aa08cc6c44d2f324809a/Soprano-1.1-80M-Q8_0.gguf",
            "https://huggingface.co/ggml-org/Soprano-1.1-80M-GGUF/resolve/main/Soprano-1.1-80M-Q8_0.gguf",
            "https://huggingface.co/ggml-org/Soprano-1.1-80M-GGUF/resolve/0000000000000000000000000000000000000000/Soprano-1.1-80M-Q8_0.gguf",
            "https://huggingface.co/ggml-org/Soprano-1.1-80M-GGUF/resolve/29f9f7b1871033ff9f35aa08cc6c44d2f324809a/other.gguf",
            "https://huggingface.co/ggml-org/other-repo/resolve/29f9f7b1871033ff9f35aa08cc6c44d2f324809a/Soprano-1.1-80M-Q8_0.gguf",
        )
        for bad_url in bad_urls:
            with self.subTest(bad_url=bad_url):
                write(self.root, "models/catalog.json", f'{{"url": "{bad_url}"}}\n')
                self.assertRuleViolation("no-ggml-or-cpp", "models/catalog.json")
                write(self.root, "models/catalog.json", f'"urls": ["{bad_url}"],\n')
                self.assertRuleViolation("no-ggml-or-cpp", "models/catalog.json")
        write(self.root, "models/catalog.json", '{"note": "from ggml-org"}\n')
        self.assertRuleViolation("no-ggml-or-cpp", "models/catalog.json")

    # Rule: forbidden-licences
    def test_forbidden_licence_gpl_in_pins(self) -> None:
        pins_path = self.root / "third_party/pins.json"
        data = json.loads(pins_path.read_text(encoding="utf-8"))
        data["pins"]["phonemis_data"]["license"] = "GPL-3.0-only"
        pins_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.assertRuleViolation("forbidden-licences", "third_party/pins.json")

    def test_forbidden_licence_lgpl_in_rust(self) -> None:
        write(self.root, "crates/siren-cpu/src/lic.rs", "// Licensed under LGPL-2.1\n")
        self.assertRuleViolation("forbidden-licences", "crates/siren-cpu/src/lic.rs")

    def test_forbidden_licence_non_commercial_in_doc(self) -> None:
        write(self.root, "docs/notes.md", "This asset is non-commercial only.\n")
        self.assertRuleViolation("forbidden-licences", "docs/notes.md")

    def test_forbidden_licence_dev_tool_must_not_be_shipped(self) -> None:
        pins_path = self.root / "third_party/pins.json"
        data = json.loads(pins_path.read_text(encoding="utf-8"))
        data["dev_tools"] = {
            "shellcheck": {
                "name": "ShellCheck",
                "version": "0.11.0",
                "url": "https://github.com/koalaman/shellcheck/releases/download/v0.11.0/shellcheck-v0.11.0.linux.x86_64.tar.xz",
                "sha256": "0" * 64,
                "license": "GPL-3.0-or-later",
                "scope": "dev-linter-only",
                "shipped": True,
            }
        }
        pins_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.assertRuleViolation("forbidden-licences", "third_party/pins.json")

    # Rule: forbidden-words
    def test_forbidden_word_espeak(self) -> None:
        write(self.root, "crates/siren-core/src/g2p.rs", "// fallback to espeak-ng\n")
        self.assertRuleViolation("forbidden-words", "crates/siren-core/src/g2p.rs")

    def test_forbidden_word_tagger_json_in_code(self) -> None:
        write(self.root, "crates/siren-core/src/loader.rs", 'const F: &str = "tagger.json";\n')
        self.assertRuleViolation("forbidden-words", "crates/siren-core/src/loader.rs")

    def test_forbidden_word_tagger_json_in_models_even_with_without(self) -> None:
        write(self.root, "models/README.md", "Used without tagger.json.\n")
        self.assertRuleViolation("forbidden-words", "models/README.md")

    def test_forbidden_word_arifilabs(self) -> None:
        write(self.root, "crates/siren-core/src/v.rs", "// ArifiLabs/llama-voice.cpp\n")
        self.assertRuleViolation("forbidden-words", "crates/siren-core/src/v.rs")

    def test_forbidden_word_personal_home_path(self) -> None:
        write(self.root, "scripts/run.sh", "#!/bin/sh\necho /home/alice/secret\n")
        self.assertRuleViolation("forbidden-words", "scripts/run.sh")

    def test_forbidden_word_server_path(self) -> None:
        write(self.root, "crates/siren-core/tests/t.rs", 'const P: &str = "/srv/data/model.bin";\n')
        self.assertRuleViolation("forbidden-words", "crates/siren-core/tests/t.rs")

    def test_forbidden_word_private_email(self) -> None:
        write(self.root, "docs/author.md", "Contact: alice@private-org.org\n")
        self.assertRuleViolation("forbidden-words", "docs/author.md")

    # Rule: gradle-no-daemon
    def test_gradle_missing_no_daemon(self) -> None:
        write(self.root, "scripts/ci.sh", "#!/bin/sh\n./gradlew test\n")
        self.assertRuleViolation("gradle-no-daemon", "scripts/ci.sh")

    def test_gradle_stop_forbidden(self) -> None:
        write(self.root, "scripts/clean.sh", "#!/bin/sh\n./gradlew --stop\n")
        self.assertRuleViolation("gradle-no-daemon", "scripts/clean.sh")

    # Rule: gradle-wrapper-pin
    def test_gradle_wrapper_missing_sha256_sum(self) -> None:
        write(
            self.root,
            "android-core/gradle/wrapper/gradle-wrapper.properties",
            "distributionUrl=https\\://services.gradle.org/distributions/gradle-9.4.1-bin.zip\n"
            "validateDistributionUrl=true\n",
        )
        write(self.root, "android-core/gradle/wrapper/gradle-wrapper.jar", b"PK\x03\x04stub")
        self.assertRuleViolation("gradle-wrapper-pin", "android-core/gradle/wrapper/gradle-wrapper.properties")

    def test_gradle_wrapper_jar_sha256_mismatch(self) -> None:
        pins_path = self.root / "third_party/pins.json"
        data = json.loads(pins_path.read_text(encoding="utf-8"))
        data["toolchain"]["gradle"] = "9.4.1"
        data["toolchain"]["gradle_bin_sha256"] = "a" * 64
        data["toolchain"]["gradle_wrapper_jar_sha256"] = "b" * 64
        pins_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        write(
            self.root,
            "android-core/gradle/wrapper/gradle-wrapper.properties",
            "distributionUrl=https\\://services.gradle.org/distributions/gradle-9.4.1-bin.zip\n"
            f"distributionSha256Sum={'a' * 64}\n"
            "validateDistributionUrl=true\n",
        )
        write(self.root, "android-core/gradle/wrapper/gradle-wrapper.jar", b"tampered-jar-bytes")
        self.assertRuleViolation("gradle-wrapper-pin", "android-core/gradle/wrapper/gradle-wrapper.jar")

    # Rule: dsp-notices
    def test_dsp_file_missing_from_licenses_md(self) -> None:
        write(
            self.root,
            "dsp/new_file.c",
            "// SPDX-License-Identifier: MIT\nint x;\n",
        )
        self.assertRuleViolation("dsp-notices", "dsp/new_file.c")

    def test_dsp_file_missing_licence_header(self) -> None:
        write(self.root, "dsp/no_header.c", "int x;\n")
        licenses = self.root / "LICENSES.md"
        licenses.write_text(
            licenses.read_text(encoding="utf-8") + "| `dsp/no_header.c` | own | MIT |\n",
            encoding="utf-8",
        )
        self.assertRuleViolation("dsp-notices", "dsp/no_header.c")

    def test_pin_missing_from_notice_and_licenses(self) -> None:
        pins_path = self.root / "third_party/pins.json"
        data = json.loads(pins_path.read_text(encoding="utf-8"))
        data["pins"]["undocumented_dep"] = {
            "name": "UndocumentedDep",
            "commit": "abcdef0123456789abcdef0123456789abcdef01",
            "url": "https://codeload.github.com/org/undoc/tar.gz/abcdef0123456789abcdef0123456789abcdef01",
            "sha256": "2" * 64,
            "license": "MIT",
        }
        pins_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        out = self.assertRuleViolation("dsp-notices", "NOTICE")
        self.assertIn("dsp-notices: LICENSES.md:", out)

    # Rule: agent-files
    def test_agent_files_rejects_claude_md(self) -> None:
        write(self.root, "CLAUDE.md", "# duplicate\n")
        self.assertRuleViolation("agent-files", "CLAUDE.md")

    def test_agent_files_rejects_nested_gemini_md(self) -> None:
        write(self.root, "docs/GEMINI.md", "# duplicate\n")
        self.assertRuleViolation("agent-files", "docs/GEMINI.md")

    def test_agent_files_rejects_symlink(self) -> None:
        link = self.root / "CLAUDE_LINK.md"
        link.symlink_to("AGENTS.md")
        self.assertRuleViolation("agent-files", "CLAUDE_LINK.md")

    # Rule: ignore-files
    def test_ignore_files_requires_build_dirs_covered(self) -> None:
        gi = self.root / ".gitignore"
        gi.write_text(gi.read_text(encoding="utf-8").replace(".toolchain/\n", ""), encoding="utf-8")
        self.assertRuleViolation("ignore-files", ".toolchain/")

    def test_ignore_files_rejects_ignoring_tracked_file(self) -> None:
        gi = self.root / ".gitignore"
        gi.write_text(gi.read_text(encoding="utf-8") + "include/siren.h\n", encoding="utf-8")
        self.assertRuleViolation("ignore-files", "include/siren.h")

    def test_ignore_files_rejects_hiding_source_in_dotignore(self) -> None:
        ig = self.root / ".ignore"
        ig.write_text(ig.read_text(encoding="utf-8") + "crates/\n", encoding="utf-8")
        self.assertRuleViolation("ignore-files", ".ignore")

    # Rule: single-homes
    def test_single_homes_rejects_copied_script_helper(self) -> None:
        write(
            self.root,
            "scripts/other.sh",
            "#!/usr/bin/env bash\nsiren_find_cargo() { echo cargo; }\n",
        )
        self.assertRuleViolation("single-homes", "scripts/other.sh")

    def test_single_homes_rejects_nested_shaders_dir(self) -> None:
        write(self.root, "crates/siren-vulkan/shaders/gemm.comp", "#version 450\n")
        self.assertRuleViolation("single-homes", "crates/siren-vulkan/shaders/gemm.comp")

    def test_single_homes_rejects_nested_dsp_dir(self) -> None:
        write(self.root, "android/dsp/stub.c", "int x;\n")
        self.assertRuleViolation("single-homes", "android/dsp/stub.c")


if __name__ == "__main__":
    unittest.main()
