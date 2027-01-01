#!/usr/bin/env python3
"""Tests for scripts/policy/dsp.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy.check_policy import check_repo
from scripts.policy.fixture import PolicyTestCase, write

_VALID_WIRE_H = """\
/* SPDX-License-Identifier: MIT
 * Shared host <-> Hexagon DSP wire contract for siren.
 */
#ifndef SIREN_DSP_WIRE_H
#define SIREN_DSP_WIRE_H

#define SIREN_DSP_MAGIC      0x5349524Eu
#define SIREN_DSP_WIRE_VER   2u

enum {
    SIREN_DSP_METHOD_PROBE = 2u,
    SIREN_DSP_METHOD_INIT,
};

enum {
    SIREN_KFLAG_FORCE_HVX = 1u << 0,
    SIREN_KFLAG_ACT_F16   = 1u << 2,
};

typedef struct {
    unsigned int magic;
    unsigned int wire_ver;
} SirenDspProbeOut;
_Static_assert(sizeof(SirenDspProbeOut) == 8u, "SirenDspProbeOut size");

#endif
"""

_VALID_WIRE_RS = """\
// SPDX-License-Identifier: MIT
// Shared repr(C) wire contract matching dsp/siren_wire.h.
pub const SIREN_DSP_MAGIC: u32 = 0x5349_524E;
pub const SIREN_DSP_WIRE_VER: u32 = 2;

pub const SIREN_DSP_METHOD_PROBE: u32 = 2;
pub const SIREN_DSP_METHOD_INIT: u32 = 3;

pub const SIREN_KFLAG_FORCE_HVX: u32 = 1 << 0;
pub const SIREN_KFLAG_ACT_F16: u32 = 1 << 2;

#[repr(C)]
pub struct SirenDspProbeOut {
    pub magic: u32,
    pub wire_ver: u32,
}

const _: () = {
    assert!(size_of::<SirenDspProbeOut>() == 8);
};
"""

_VALID_EXPORTS_MAP = """\
{
    global:
        siren_dsp_skel_handle_invoke;
    local:
        *;
};
"""

_VALID_SKEL_C = """\
/* SPDX-License-Identifier: MIT
 * Single translation unit for siren Hexagon v75 DSP skeleton.
 */
int siren_dsp_skel_handle_invoke(void) { return 0; }
"""

_VALID_CHECK_ELF = """\
#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Verifies libsiren-htp-v75.so ELF layout and exports.
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--export", default="siren_dsp_skel_handle_invoke")
"""

_VALID_BUILD_HEXAGON = """\
#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds libsiren-htp-v75.so.
dsp_version="v75"
soname="libsiren-htp-${dsp_version}.so"
ld.lld --version-script "${dsp_dir}/exports.map" -o "${soname}"
python3 check_dsp_elf.py \\
    --soname "${soname}" \\
    --export siren_dsp_skel_handle_invoke \\
    --arch-flag 0x75
"""

_VALID_FASTRPC_RS = """\
// SPDX-License-Identifier: MIT
// FastRPC loader and URI builder.
pub fn skeleton_filename(arch: u32) -> String {
    format!("libsiren-htp-v{arch}.so")
}
pub fn skeleton_uri(arch: u32) -> String {
    format!(
        "file:///{}?siren_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
        skeleton_filename(arch)
    )
}
"""

_VALID_HMX_UTILS = """\
/* SPDX-License-Identifier: MIT
 * Clean-room Hexagon Matrix eXtension (HMX) helpers for siren.
 * Sources: Google XNNPACK (BSD-3-Clause), Upstream LLVM (Apache-2.0).
 */
#pragma once
"""


class DspPolicyTests(PolicyTestCase):
    def _write_valid_dsp_workspace(self) -> None:
        write(self.root, "dsp/siren_wire.h", _VALID_WIRE_H)
        write(self.root, "crates/siren-hexagon/src/wire.rs", _VALID_WIRE_RS)
        write(self.root, "dsp/exports.map", _VALID_EXPORTS_MAP)
        write(self.root, "dsp/siren_dsp_skel.c", _VALID_SKEL_C)
        write(self.root, "dsp/check_dsp_elf.py", _VALID_CHECK_ELF)
        write(self.root, "scripts/build-hexagon.sh", _VALID_BUILD_HEXAGON)
        write(self.root, "crates/siren-hexagon/src/fastrpc.rs", _VALID_FASTRPC_RS)
        write(self.root, "dsp/include/hmx-utils.h", _VALID_HMX_UTILS)
        write(
            self.root,
            "dsp/imports-allowlist.txt",
            "# Adapted from Roar (MIT) imports allowlist for libsiren-htp-v75.so.\nabort\n",
        )
        licenses = self.root / "LICENSES.md"
        licenses.write_text(
            licenses.read_text(encoding="utf-8")
            + "| `dsp/siren_wire.h` | own | MIT |\n"
            + "| `dsp/exports.map` | own | MIT |\n"
            + "| `dsp/check_dsp_elf.py` | own | MIT |\n"
            + "| `dsp/imports-allowlist.txt` | own | MIT |\n",
            encoding="utf-8",
        )

    def test_valid_dsp_workspace_passes(self) -> None:
        self._write_valid_dsp_workspace()
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))

    # Rule: dsp-lib-name
    def test_dsp_lib_name_rejects_wrong_build_soname(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "scripts/build-hexagon.sh",
            _VALID_BUILD_HEXAGON.replace("libsiren-htp-${dsp_version}.so", "libother-${dsp_version}.so"),
        )
        self.assertRuleViolation("dsp-lib-name", "scripts/build-hexagon.sh")

    def test_dsp_lib_name_rejects_missing_check_elf_lib(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/check_dsp_elf.py",
            _VALID_CHECK_ELF.replace("libsiren-htp-v75.so", "libother-v75.so"),
        )
        self.assertRuleViolation("dsp-lib-name", "dsp/check_dsp_elf.py")

    def test_dsp_lib_name_rejects_wrong_fastrpc_filename(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/fastrpc.rs",
            _VALID_FASTRPC_RS.replace("libsiren-htp-v{arch}.so", "libother-htp-v{arch}.so"),
        )
        self.assertRuleViolation("dsp-lib-name", "crates/siren-hexagon/src/fastrpc.rs")

    def test_dsp_lib_name_rejects_foreign_htp_so_names(self) -> None:
        self._write_valid_dsp_workspace()
        for bad_so in ("libroar-htp-v75.so", "libaegon-htp-v75.so", "libggml-htp-v75.so", "libcdsp_skel_v75.so"):
            with self.subTest(bad_so=bad_so):
                write(
                    self.root,
                    "android-core/DspNotes.kt",
                    f'const val SKEL = "{bad_so}"\n',
                )
                self.assertRuleViolation("dsp-lib-name", "android-core/DspNotes.kt")

    # Rule: dsp-exports
    def test_dsp_exports_rejects_extra_global_symbol(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/exports.map",
            "{\n    global:\n        siren_dsp_skel_handle_invoke;\n        extra_sym;\n    local:\n        *;\n};\n",
        )
        self.assertRuleViolation("dsp-exports", "dsp/exports.map")

    def test_dsp_exports_rejects_missing_local_star(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/exports.map",
            "{\n    global:\n        siren_dsp_skel_handle_invoke;\n};\n",
        )
        self.assertRuleViolation("dsp-exports", "dsp/exports.map")

    def test_dsp_exports_rejects_missing_skel_definition(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/siren_dsp_skel.c",
            "/* SPDX-License-Identifier: MIT\n * Broken skeleton.\n */\nint other_fn(void) { return 0; }\n",
        )
        self.assertRuleViolation("dsp-exports", "dsp/siren_dsp_skel.c")

    def test_dsp_exports_rejects_wrong_check_elf_default(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/check_dsp_elf.py",
            _VALID_CHECK_ELF.replace('default="siren_dsp_skel_handle_invoke"', 'default="wrong_sym"'),
        )
        self.assertRuleViolation("dsp-exports", "dsp/check_dsp_elf.py")

    def test_dsp_exports_rejects_missing_build_flags(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "scripts/build-hexagon.sh",
            _VALID_BUILD_HEXAGON.replace("--version-script \"${dsp_dir}/exports.map\"", ""),
        )
        self.assertRuleViolation("dsp-exports", "scripts/build-hexagon.sh")

        write(
            self.root,
            "scripts/build-hexagon.sh",
            _VALID_BUILD_HEXAGON.replace("--export siren_dsp_skel_handle_invoke", ""),
        )
        self.assertRuleViolation("dsp-exports", "scripts/build-hexagon.sh")

    def test_dsp_exports_rejects_wrong_fastrpc_uri(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/fastrpc.rs",
            _VALID_FASTRPC_RS.replace("?siren_dsp_skel_handle_invoke", "?other_invoke"),
        )
        self.assertRuleViolation("dsp-exports", "crates/siren-hexagon/src/fastrpc.rs")

    # Rule: dsp-wire-match
    def test_dsp_wire_match_accepts_synchronized_version_bump_and_new_flag(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/siren_wire.h",
            _VALID_WIRE_H.replace(
                "#define SIREN_DSP_WIRE_VER   2u",
                "#define SIREN_DSP_WIRE_VER   3u",
            ).replace(
                "SIREN_KFLAG_ACT_F16   = 1u << 2,",
                "SIREN_KFLAG_ACT_F16   = 1u << 2,\n    SIREN_KFLAG_NEW_OPT   = 1u << 12,",
            ),
        )
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace(
                "pub const SIREN_DSP_WIRE_VER: u32 = 2;",
                "pub const SIREN_DSP_WIRE_VER: u32 = 3;",
            ).replace(
                "pub const SIREN_KFLAG_ACT_F16: u32 = 1 << 2;",
                "pub const SIREN_KFLAG_ACT_F16: u32 = 1 << 2;\npub const SIREN_KFLAG_NEW_OPT: u32 = 1 << 12;",
            ),
        )
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))

    def test_dsp_wire_match_rejects_version_drift(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace("SIREN_DSP_WIRE_VER: u32 = 2;", "SIREN_DSP_WIRE_VER: u32 = 9;"),
        )
        self.assertRuleViolation("dsp-wire-match", "SIREN_DSP_WIRE_VER")

    def test_dsp_wire_match_rejects_missing_constant_either_side(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace("pub const SIREN_KFLAG_ACT_F16: u32 = 1 << 2;\n", ""),
        )
        self.assertRuleViolation("dsp-wire-match", "SIREN_KFLAG_ACT_F16")

    def test_dsp_wire_match_rejects_struct_size_drift(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace(
                "assert!(size_of::<SirenDspProbeOut>() == 8);",
                "assert!(size_of::<SirenDspProbeOut>() == 16);",
            ),
        )
        self.assertRuleViolation("dsp-wire-match", "SirenDspProbeOut")

    def test_dsp_wire_match_rejects_swapped_struct_fields(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace(
                "    pub magic: u32,\n    pub wire_ver: u32,\n",
                "    pub wire_ver: u32,\n    pub magic: u32,\n",
            ),
        )
        self.assertRuleViolation("dsp-wire-match", "field layout mismatch")

    def test_dsp_wire_match_rejects_same_size_field_type_drift(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace("pub wire_ver: u32,", "pub wire_ver: i32,"),
        )
        self.assertRuleViolation("dsp-wire-match", "field layout mismatch")

    def test_dsp_exports_rejects_missing_exports_map(self) -> None:
        self._write_valid_dsp_workspace()
        (self.root / "dsp/exports.map").unlink()
        self.assertRuleViolation("dsp-exports", "dsp/exports.map")

    def test_dsp_lib_name_rejects_hyphenated_foreign_htp_name(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/note.c",
            "/* SPDX-License-Identifier: MIT\n * Test foreign hyphenated HTP name.\n */\n"
            'const char *s = "libfoo-bar-htp-v75.so";\n',
        )
        self.assertRuleViolation("dsp-lib-name", "libfoo-bar-htp-v75.so")

    def test_dsp_wire_match_accepts_pub_crate_const(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace("pub const SIREN_KFLAG_ACT_F16", "pub(crate) const SIREN_KFLAG_ACT_F16"),
        )
        violations, _ = check_repo(self.root)
        self.assertEqual(violations, [], "\n".join(v.format() for v in violations))

    def test_dsp_wire_match_rejects_missing_required_magic(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/siren_wire.h",
            _VALID_WIRE_H.replace("#define SIREN_DSP_MAGIC      0x5349524Eu\n", ""),
        )
        write(
            self.root,
            "crates/siren-hexagon/src/wire.rs",
            _VALID_WIRE_RS.replace("pub const SIREN_DSP_MAGIC: u32 = 0x5349_524E;\n", ""),
        )
        self.assertRuleViolation("dsp-wire-match", "SIREN_DSP_MAGIC")

    # Rule: dsp-provenance
    def test_dsp_provenance_rejects_missing_spdx(self) -> None:
        self._write_valid_dsp_workspace()
        write(self.root, "dsp/mystery.h", "// Some helper header without license.\n#pragma once\n")
        self.assertRuleViolation("dsp-provenance", "dsp/mystery.h")

    def test_dsp_provenance_rejects_bare_spdx_without_description(self) -> None:
        self._write_valid_dsp_workspace()
        write(self.root, "dsp/bare.h", "// SPDX-License-Identifier: MIT\n#pragma once\n")
        self.assertRuleViolation("dsp-provenance", "dsp/bare.h")

    def test_dsp_provenance_rejects_proprietary_markers(self) -> None:
        self._write_valid_dsp_workspace()
        for marker in ("Qualcomm Technologies", "All Rights Reserved", "Proprietary", "Confidential"):
            with self.subTest(marker=marker):
                write(
                    self.root,
                    "dsp/bad_mark.h",
                    f"// SPDX-License-Identifier: MIT\n// {marker} notice.\n#pragma once\n",
                )
                self.assertRuleViolation("dsp-provenance", "dsp/bad_mark.h")

    def test_dsp_provenance_checks_hmx_utils_clean_room(self) -> None:
        self._write_valid_dsp_workspace()
        write(
            self.root,
            "dsp/include/hmx-utils.h",
            "/* SPDX-License-Identifier: MIT\n * Ported from Qualcomm SDK headers.\n */\n#pragma once\n",
        )
        self.assertRuleViolation("dsp-provenance", "dsp/include/hmx-utils.h")


if __name__ == "__main__":
    unittest.main()
