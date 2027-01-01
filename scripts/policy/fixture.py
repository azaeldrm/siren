"""Shared synthetic repository fixture and PolicyTestCase helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.policy.check_policy import check_repo

CHECKER = Path(__file__).resolve().with_name("check_policy.py")

# Rules proven to fail and be caught by assertRuleViolation during this process.
CAUGHT_RULES: set[str] = set()


def write(root: Path, rel: str, content: str | bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


_CLEAN_FILES_CACHE: list[tuple[str, bytes]] | None = None
_CLEAN_DIRS_CACHE: list[str] | None = None


def _build_clean_template() -> tuple[list[str], list[tuple[str, bytes]]]:
    import os

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _populate_clean_repo(tmp)
        dirs: set[str] = set()
        files: list[tuple[str, bytes]] = []
        for dirpath, _dirnames, filenames in os.walk(tmp):
            base = Path(dirpath)
            rel_dir = base.relative_to(tmp).as_posix()
            if rel_dir != ".":
                dirs.add(rel_dir)
            for fname in filenames:
                full = base / fname
                files.append((full.relative_to(tmp).as_posix(), full.read_bytes()))
        return sorted(dirs), sorted(files)


def make_clean_repo(root: Path) -> None:
    global _CLEAN_DIRS_CACHE, _CLEAN_FILES_CACHE
    if _CLEAN_DIRS_CACHE is None or _CLEAN_FILES_CACHE is None:
        _CLEAN_DIRS_CACHE, _CLEAN_FILES_CACHE = _build_clean_template()
    for rel_dir in _CLEAN_DIRS_CACHE:
        (root / rel_dir).mkdir(parents=True, exist_ok=True)
    for rel, data in _CLEAN_FILES_CACHE:
        (root / rel).write_bytes(data)


def _populate_clean_repo(root: Path) -> None:
    pins = {
        "format": 1,
        "toolchain": {"rust_tested": "1.100.1"},
        "pins": {
            "llvm_hexagon": {
                "name": "llvm/llvm-project (Hexagon target)",
                "commit": "a3d24e4a4eb6066c4f3cb0cab31c452994c1c635",
                "url": "https://github.com/llvm/llvm-project.git",
                "license": "Apache-2.0 WITH LLVM-exception",
                "use": "External Hexagon LLVM toolchain",
            },
            "phonemis_data": {
                "name": "Phonemis (data only)",
                "commit": "5ec260e33127de044bda7147f52cea27a7e2e491",
                "url": "https://codeload.github.com/software-mansion-labs/Phonemis/tar.gz/5ec260e33127de044bda7147f52cea27a7e2e491",
                "sha256": "0" * 64,
                "license": "MIT",
                "use": "English G2P dictionary data (used without tagger.json)",
            },
        },
    }
    write(root, "third_party/pins.json", json.dumps(pins, indent=2) + "\n")
    write(
        root,
        "AGENTS.md",
        "# AGENTS.md\n"
        "- No ggml, no llama.cpp, no C++.\n"
        "- No GPL code, no `espeak`/`espeak-ng`, no `tagger.json`, no `ArifiLabs/llama-voice.cpp`.\n"
        "- Always run Gradle with `--no-daemon`; never run `./gradlew --stop`.\n",
    )
    write(
        root,
        "NOTICE",
        "llvm_hexagon (Apache-2.0 WITH LLVM-exception)\n"
        "phonemis_data (Phonemis, MIT). Used without tagger.json.\n",
    )
    write(
        root,
        "LICENSES.md",
        "# Licences\n"
        "## Copied files\n"
        "| `dsp/include/hmx-utils.h` | clean-room | MIT |\n"
        "| `dsp/siren_dsp_skel.c` | clean-room | MIT |\n"
        "| `dsp/exports.map` | own | MIT |\n"
        "| `dsp/check_dsp_elf.py` | own | MIT |\n"
        "## Pins\n"
        "- llvm_hexagon (Apache-2.0 WITH LLVM-exception)\n"
        "- phonemis_data (Phonemis, MIT)\n"
        "---- LLVM Exceptions to the Apache 2.0 License ----\n"
        "GPLv2 compatibility clause.\n",
    )
    crates = [
        "siren-core",
        "siren-cpu",
        "siren-engine",
        "siren-families",
        "siren-hexagon",
        "siren-vulkan",
        "siren-abi",
    ]
    write(
        root,
        "Cargo.toml",
        '[workspace]\nresolver = "2"\nmembers = [\n'
        + "".join(f'    "crates/{c}",\n' for c in crates)
        + "]\n",
    )
    lock_blocks = ["version = 4\n"]
    for c in crates:
        write(
            root,
            f"crates/{c}/Cargo.toml",
            f'[package]\nname = "{c}"\nversion = "0.1.0"\nedition = "2021"\n',
        )
        lock_blocks.append(f'[[package]]\nname = "{c}"\nversion = "0.1.0"\n')
    write(root, "Cargo.lock", "\n".join(lock_blocks))

    write(
        root,
        "include/siren.h",
        "#pragma once\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#define SIREN_ABI_VERSION 1\n"
        "typedef enum siren_status {\n"
        "    SIREN_OK = 0,\n"
        "    SIREN_ERR_INVALID_ARG = 1\n"
        "} siren_status;\n"
        "typedef struct siren_engine siren_engine;\n"
        "typedef struct siren_params {\n"
        "    size_t struct_size;\n"
        "    int32_t threads;\n"
        "    const char *model_dir;\n"
        "} siren_params;\n"
        "int32_t siren_abi_version(void);\n"
        "siren_status siren_init(const siren_params *p, siren_engine **out);\n",
    )
    write(
        root,
        "crates/siren-abi/siren.map",
        "{\n    global:\n        siren_*;\n    local:\n        *;\n};\n",
    )
    write(
        root,
        "crates/siren-abi/src/types.rs",
        "use std::ffi::c_char;\n"
        "pub const SIREN_ABI_VERSION: i32 = 1;\n"
        "pub const SIREN_OK: i32 = 0;\n"
        "pub const SIREN_ERR_INVALID_ARG: i32 = 1;\n"
        "pub struct SirenEngine { _x: u8 }\n"
        "#[repr(C)]\n"
        "pub struct SirenParams {\n"
        "    pub struct_size: usize,\n"
        "    pub threads: i32,\n"
        "    pub model_dir: *const c_char,\n"
        "}\n",
    )
    write(
        root,
        "crates/siren-abi/src/lib.rs",
        "pub mod types;\n"
        "use types::*;\n"
        "// SAFETY: Exported C ABI symbol.\n"
        "#[unsafe(no_mangle)]\n"
        "// SAFETY: Pure constant return.\n"
        'pub unsafe extern "C" fn siren_abi_version() -> i32 { SIREN_ABI_VERSION }\n'
        "// SAFETY: Exported C ABI symbol.\n"
        "#[unsafe(no_mangle)]\n"
        "// SAFETY: Minimal fixture stub.\n"
        'pub unsafe extern "C" fn siren_init(p: *const SirenParams, out: *mut *mut SirenEngine) -> i32 { SIREN_OK }\n',
    )
    write(
        root,
        "crates/siren-core/src/lib.rs",
        "pub fn ok() -> usize {\n"
        "    let v = [1u8];\n"
        "    // SAFETY: index 0 is in bounds for a 1-element array.\n"
        "    unsafe { *v.as_ptr() as usize }\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn env_allowed_in_tests() {\n"
        '        let _ = std::env::var("SIREN_TEST");\n'
        '        let _ = "libtest_only.so";\n'
        "    }\n"
        "}\n",
    )
    write(root, "crates/siren-cpu/src/lib.rs", "pub fn add(a: f32, b: f32) -> f32 { a + b }\n")
    write(
        root,
        "crates/siren-engine/src/lib.rs",
        "#![forbid(unsafe_code)]\npub mod registry;\n",
    )
    write(
        root,
        "crates/siren-engine/src/registry.rs",
        'pub const FAMILIES: &[&str] = &["kokoro", "phonon", "soprano"];\n',
    )
    write(
        root,
        "crates/siren-families/src/lib.rs",
        "#![forbid(unsafe_code)]\npub mod kokoro;\npub mod phonon;\n",
    )
    write(
        root,
        "crates/siren-families/src/kokoro/mod.rs",
        'pub fn name() -> &\'static str { "kokoro" }\n',
    )
    write(
        root,
        "crates/siren-families/src/phonon/mod.rs",
        'pub fn name() -> &\'static str { "phonon" }\n',
    )
    write(
        root,
        "crates/siren-vulkan/src/lib.rs",
        'pub const LIB: &str = "libvulkan.so";\n',
    )
    write(
        root,
        "crates/siren-hexagon/src/lib.rs",
        'pub const RPC: &str = "libcdsprpc.so";\n'
        'pub const DSP: &str = "libsiren-htp-v75.so";\n'
        "pub fn env_note() {\n"
        '    let _ = std::env::var("ADSP_LIBRARY_PATH"); // policy-allow: fastrpc-env-interop\n'
        "}\n",
    )
    write(
        root,
        "crates/siren-abi/src/bin/siren.rs",
        'fn main() { let _ = std::env::var("SIREN_DEV"); }\n',
    )
    write(
        root,
        "dsp/include/hmx-utils.h",
        "// SPDX-License-Identifier: MIT\n// Clean-room HMX helper stubs.\n#pragma once\n",
    )
    write(
        root,
        "dsp/siren_dsp_skel.c",
        "// SPDX-License-Identifier: MIT\n// Minimal FastRPC skeleton stub.\nint siren_dsp_skel_handle_invoke(void) { return 0; }\n",
    )
    write(
        root,
        "dsp/exports.map",
        "{\n    global:\n        siren_dsp_skel_handle_invoke;\n    local:\n        *;\n};\n",
    )
    write(
        root,
        "dsp/check_dsp_elf.py",
        '#!/usr/bin/env python3\n# SPDX-License-Identifier: MIT\n# Checks libsiren-htp-v75.so ELF layout.\n'
        'import argparse\nap = argparse.ArgumentParser()\n'
        'ap.add_argument("--export", default="siren_dsp_skel_handle_invoke")\n',
    )
    write(
        root,
        "crates/siren-hexagon/src/fastrpc.rs",
        '// SPDX-License-Identifier: MIT\n'
        'pub fn skel(arch: u32) -> String { format!("libsiren-htp-v{arch}.so") }\n'
        'pub fn uri(arch: u32) -> String { format!("file:///{}?siren_dsp_skel_handle_invoke&_modver=1.0", skel(arch)) }\n',
    )
    write(
        root,
        "scripts/build-hexagon.sh",
        '#!/usr/bin/env bash\n# SPDX-License-Identifier: MIT\n# Builds libsiren-htp-v75.so.\n'
        'dsp_version="v75"\nsoname="libsiren-htp-${dsp_version}.so"\n'
        'ld.lld --version-script exports.map -o "${soname}"\n'
        'python3 dsp/check_dsp_elf.py --export siren_dsp_skel_handle_invoke\n',
    )
    write(
        root,
        "scripts/build.sh",
        "#!/usr/bin/env bash\n./gradlew --no-daemon assembleRelease\n",
    )
    write(
        root,
        "scripts/lib/toolchain.sh",
        "#!/usr/bin/env bash\nsiren_repo_root() { pwd; }\n",
    )
    write(
        root,
        ".gitignore",
        "target/\nbuild/\nbuild-*/\n.cxx/\n.gradle/\n.kotlin/\ndist/\nout/\n.local/\n.toolchain/\n__pycache__/\n",
    )
    write(
        root,
        ".ignore",
        "Cargo.lock\ntests/fixtures/*/manifest.json\n",
    )
    write(
        root,
        "models/catalog.json",
        json.dumps(
            {
                "format": 1,
                "models": [
                    {
                        "id": "demo-en",
                        "family": "kokoro",
                        "name": "Demo Model",
                        "languages": ["en-US"],
                        "license": "Apache-2.0",
                        "published": False,
                        "default_voice": "af_heart",
                        "files": {
                            "model": {
                                "path": "demo.gguf",
                                "url": "https://huggingface.co/org/model/resolve/0123456789abcdef0123456789abcdef01234567/demo.gguf",
                                "size": 1234,
                                "sha256": "a" * 64,
                            }
                        },
                    }
                ],
            },
            indent=2,
        )
        + "\n",
    )


def run_checker_cli(root: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--root", str(root), *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )


def init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(root),
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Tester"],
        cwd=str(root),
        check=True,
    )


def _reset_repo_dir(root: Path) -> None:
    import os
    import shutil

    global _CLEAN_DIRS_CACHE, _CLEAN_FILES_CACHE
    if _CLEAN_DIRS_CACHE is None or _CLEAN_FILES_CACHE is None:
        _CLEAN_DIRS_CACHE, _CLEAN_FILES_CACHE = _build_clean_template()
    expected_files = dict(_CLEAN_FILES_CACHE)
    expected_dirs = set(_CLEAN_DIRS_CACHE)

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        base = Path(dirpath)
        rel_dir = base.relative_to(root).as_posix()
        for d in list(dirnames):
            full_d = base / d
            rel_d = full_d.relative_to(root).as_posix()
            if full_d.is_symlink():
                full_d.unlink()
                dirnames.remove(d)
            elif rel_d not in expected_dirs:
                shutil.rmtree(full_d)
                dirnames.remove(d)
        for fname in filenames:
            full_f = base / fname
            rel_f = full_f.relative_to(root).as_posix()
            if full_f.is_symlink() or rel_f not in expected_files:
                full_f.unlink()
            elif full_f.read_bytes() != expected_files[rel_f]:
                full_f.write_bytes(expected_files[rel_f])
        if rel_dir != "." and rel_dir not in expected_dirs:
            shutil.rmtree(base)

    for rel_dir in _CLEAN_DIRS_CACHE:
        p = root / rel_dir
        if not p.is_dir():
            p.mkdir(parents=True, exist_ok=True)
    for rel, data in _CLEAN_FILES_CACHE:
        p = root / rel
        if not p.exists():
            p.write_bytes(data)


class PolicyTestCase(unittest.TestCase):
    _shared_tmp: tempfile.TemporaryDirectory[str] | None = None
    _shared_root: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._shared_tmp = tempfile.TemporaryDirectory()
        cls._shared_root = Path(cls._shared_tmp.name)
        make_clean_repo(cls._shared_root)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._shared_tmp is not None:
            cls._shared_tmp.cleanup()
            cls._shared_tmp = None
            cls._shared_root = None
        super().tearDownClass()

    def setUp(self) -> None:
        assert self._shared_root is not None
        self.root = self._shared_root
        _reset_repo_dir(self.root)

    def tearDown(self) -> None:
        pass

    def assertRuleViolation(
        self,
        rule_id: str,
        path_substr: str | None = None,
        tracked_only: bool = False,
    ) -> str:
        violations, _ = check_repo(self.root, tracked_only=tracked_only)
        lines = [v.format() for v in violations]
        output = "\n".join(lines)
        self.assertTrue(
            violations,
            f"expected violation '{rule_id}', got no violations",
        )
        prefix = f"{rule_id}: "
        matching = [line for line in lines if line.startswith(prefix)]
        self.assertTrue(
            matching,
            f"expected rule '{rule_id}' in output, got:\n{output}",
        )
        if path_substr is not None:
            self.assertTrue(
                any(path_substr in line for line in matching),
                f"expected '{path_substr}' in {rule_id} lines:\n" + "\n".join(matching),
            )
        CAUGHT_RULES.add(rule_id)
        return output
