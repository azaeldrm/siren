#!/usr/bin/env python3
"""Tests for scripts/policy/abi.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy.check_policy import check_repo
from scripts.policy.fixture import PolicyTestCase, write


class AbiPolicyTests(PolicyTestCase):
    # Rule: allowed-dlopen-only
    def test_allowed_dlopen_rejects_arbitrary_so(self) -> None:
        write(
            self.root,
            "crates/siren-core/src/dl.rs",
            'pub const BAD: &str = "libevil.so";\n',
        )
        self.assertRuleViolation("allowed-dlopen-only", "crates/siren-core/src/dl.rs")

    def test_allowed_dlopen_rejects_dsp_so_outside_hexagon(self) -> None:
        write(
            self.root,
            "crates/siren-cpu/src/dl.rs",
            'pub const BAD: &str = "libsiren-htp-v75.so";\n',
        )
        self.assertRuleViolation("allowed-dlopen-only", "crates/siren-cpu/src/dl.rs")

    def test_allowed_dlopen_allows_libvulkan_so_1_in_vulkan(self) -> None:
        write(
            self.root,
            "crates/siren-vulkan/src/loader.rs",
            'pub const OK: &str = "libvulkan.so.1";\n',
        )
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))

    def test_allowed_dlopen_rejects_libvulkan_so_1_outside_vulkan(self) -> None:
        write(
            self.root,
            "crates/siren-core/src/dl.rs",
            'pub const BAD: &str = "libvulkan.so.1";\n',
        )
        self.assertRuleViolation("allowed-dlopen-only", "crates/siren-core/src/dl.rs")

    def test_allowed_dlopen_rejects_other_so_1_in_vulkan(self) -> None:
        write(
            self.root,
            "crates/siren-vulkan/src/loader.rs",
            'pub const BAD: &str = "libevil.so.1";\n',
        )
        self.assertRuleViolation("allowed-dlopen-only", "crates/siren-vulkan/src/loader.rs")

    # Rule: c-abi
    def test_c_abi_rejects_missing_rust_function(self) -> None:
        lib = self.root / "crates/siren-abi/src/lib.rs"
        text = lib.read_text(encoding="utf-8")
        text = text.replace(
            "// SAFETY: Exported C ABI symbol.\n"
            "#[unsafe(no_mangle)]\n"
            "// SAFETY: Minimal fixture stub.\n"
            'pub unsafe extern "C" fn siren_init(p: *const SirenParams, out: *mut *mut SirenEngine) -> i32 { SIREN_OK }\n',
            "",
        )
        lib.write_text(text, encoding="utf-8")
        self.assertRuleViolation("c-abi", "siren_init")

    def test_c_abi_rejects_changed_function_type(self) -> None:
        lib = self.root / "crates/siren-abi/src/lib.rs"
        text = lib.read_text(encoding="utf-8").replace(
            'pub unsafe extern "C" fn siren_abi_version() -> i32',
            'pub unsafe extern "C" fn siren_abi_version() -> i64',
        )
        lib.write_text(text, encoding="utf-8")
        self.assertRuleViolation("c-abi", "siren_abi_version")

    def test_c_abi_rejects_missing_map_export(self) -> None:
        map_path = self.root / "crates/siren-abi/siren.map"
        map_path.write_text("{\n    global:\n        siren_abi_version;\n    local:\n        *;\n};\n", encoding="utf-8")
        self.assertRuleViolation("c-abi", "siren_init")

    # Rule: c-abi-types
    def test_c_abi_types_rejects_swapped_struct_fields(self) -> None:
        types = self.root / "crates/siren-abi/src/types.rs"
        text = types.read_text(encoding="utf-8").replace(
            "    pub threads: i32,\n    pub model_dir: *const c_char,\n",
            "    pub model_dir: *const c_char,\n    pub threads: i32,\n",
        )
        types.write_text(text, encoding="utf-8")
        self.assertRuleViolation("c-abi-types", "SirenParams")

    def test_c_abi_types_rejects_changed_enum_value(self) -> None:
        types = self.root / "crates/siren-abi/src/types.rs"
        text = types.read_text(encoding="utf-8").replace(
            "pub const SIREN_ERR_INVALID_ARG: i32 = 1;",
            "pub const SIREN_ERR_INVALID_ARG: i32 = 9;",
        )
        types.write_text(text, encoding="utf-8")
        self.assertRuleViolation("c-abi-types", "SIREN_ERR_INVALID_ARG")

    def test_c_abi_types_rejects_changed_field_type(self) -> None:
        types = self.root / "crates/siren-abi/src/types.rs"
        text = types.read_text(encoding="utf-8").replace(
            "    pub threads: i32,",
            "    pub threads: i64,",
        )
        types.write_text(text, encoding="utf-8")
        self.assertRuleViolation("c-abi-types", "SirenParams")

    def test_c_abi_types_supports_raw_identifier_field(self) -> None:
        header = self.root / "include/siren.h"
        header.write_text(
            header.read_text(encoding="utf-8").replace(
                "typedef struct siren_engine siren_engine;\n",
                "typedef struct siren_engine siren_engine;\n"
                "typedef struct siren_event {\n"
                "    size_t struct_size;\n"
                "    int32_t type;\n"
                "} siren_event;\n",
            ),
            encoding="utf-8",
        )
        types = self.root / "crates/siren-abi/src/types.rs"
        types.write_text(
            types.read_text(encoding="utf-8")
            + "\n#[repr(C)]\n"
            + "pub struct SirenEvent {\n"
            + "    pub struct_size: usize,\n"
            + "    pub r#type: i32,\n"
            + "}\n",
            encoding="utf-8",
        )
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))


if __name__ == "__main__":
    unittest.main()
