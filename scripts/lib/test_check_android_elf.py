#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-tests for scripts/lib/check_android_elf.py using synthetic ELF64 AArch64 images."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_android_elf as mod


def build_synthetic_elf(
    *,
    e_type: int = mod.ET_DYN,
    e_machine: int = mod.EM_AARCH64,
    p_align: int = 0x4000,
    soname: str | None = "libsiren.so",
    needed: tuple[str, ...] = ("libc.so", "libm.so", "libdl.so", "liblog.so"),
    exports: tuple[str, ...] = ("siren_abi_version", "siren_status_name"),
    local_symbols: tuple[str, ...] = ("internal_helper",),
    undefined_symbols: tuple[str, ...] = ("malloc",),
    extra_bytes: bytes = b"",
    include_dynamic: bool = True,
    include_dynsym: bool = True,
) -> bytes:
    """Build a minimal valid ELF64 LE binary with PT_LOAD, PT_DYNAMIC, .dynstr, and .dynsym."""
    # Build .dynstr with leading NUL byte.
    dynstr = bytearray(b"\x00")

    def add_str(s: str) -> int:
        off = len(dynstr)
        dynstr.extend(s.encode("utf-8"))
        dynstr.append(0)
        return off

    needed_offs = [add_str(lib) for lib in needed]
    soname_off = add_str(soname) if soname is not None else None

    # Build .dynsym (symbol 0 is STN_UNDEF).
    dynsym = bytearray(struct.pack(mod.SYM_FMT, 0, 0, 0, 0, 0, 0))
    for sym in undefined_symbols:
        name_off = add_str(sym)
        dynsym.extend(
            struct.pack(mod.SYM_FMT, name_off, (mod.STB_GLOBAL << 4) | 2, 0, mod.SHN_UNDEF, 0, 0)
        )
    for sym in local_symbols:
        name_off = add_str(sym)
        dynsym.extend(
            struct.pack(mod.SYM_FMT, name_off, (0 << 4) | 2, 0, 1, 0x1000, 16)
        )
    for sym in exports:
        name_off = add_str(sym)
        dynsym.extend(
            struct.pack(mod.SYM_FMT, name_off, (mod.STB_GLOBAL << 4) | 2, 0, 1, 0x2000, 16)
        )

    # Compute layout:
    # [EHDR][PHDRs][.dynstr][.dynsym][.dynamic][extra_bytes][SHDRs]
    ph_count = 1 + (1 if include_dynamic else 0)
    ehdr_size = mod.EHDR_SIZE
    phoff = ehdr_size
    cur = phoff + ph_count * mod.PHDR_SIZE

    dynstr_off = cur
    cur += len(dynstr)

    # Align .dynsym to 8 bytes.
    while cur % 8 != 0:
        cur += 1
    dynsym_pad = cur - (dynstr_off + len(dynstr))
    dynsym_off = cur
    cur += len(dynsym)

    # Build .dynamic referencing dynstr virtual address == file offset.
    dyn_entries: list[tuple[int, int]] = []
    for off in needed_offs:
        dyn_entries.append((mod.DT_NEEDED, off))
    if soname_off is not None:
        dyn_entries.append((mod.DT_SONAME, soname_off))
    dyn_entries.append((mod.DT_STRTAB, dynstr_off))
    dyn_entries.append((mod.DT_STRSZ, len(dynstr)))
    dyn_entries.append((mod.DT_NULL, 0))
    dynamic_bytes = b"".join(struct.pack(mod.DYN_FMT, tag, val) for tag, val in dyn_entries)

    dynamic_off = cur
    if include_dynamic:
        cur += len(dynamic_bytes)

    extra_off = cur
    cur += len(extra_bytes)

    while cur % 8 != 0:
        cur += 1
    sh_pad = cur - (extra_off + len(extra_bytes))
    shoff = cur

    # Section headers:
    # 0: SHT_NULL
    # 1: .dynstr (SHT_STRTAB)
    # 2: .dynsym (SHT_DYNSYM, sh_link = 1) — omitted if not include_dynsym
    shdrs: list[bytes] = [
        struct.pack(mod.SHDR_FMT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack(
            mod.SHDR_FMT, 0, mod.SHT_STRTAB, 2, dynstr_off, dynstr_off, len(dynstr), 0, 0, 1, 0
        ),
    ]
    if include_dynsym:
        shdrs.append(
            struct.pack(
                mod.SHDR_FMT,
                0,
                mod.SHT_DYNSYM,
                2,
                dynsym_off,
                dynsym_off,
                len(dynsym),
                1,
                1 + len(undefined_symbols) + len(local_symbols),
                8,
                mod.SYM_SIZE,
            )
        )

    sh_bytes = b"".join(shdrs)
    total_size = shoff + len(sh_bytes)

    e_ident = mod.EI_MAG + bytes([mod.ELFCLASS64, mod.ELFDATA2LSB, 1, 0]) + b"\x00" * 8
    ehdr = struct.pack(
        mod.EHDR_FMT,
        e_ident,
        e_type,
        e_machine,
        1,
        0,
        phoff,
        shoff,
        0,
        ehdr_size,
        mod.PHDR_SIZE,
        ph_count,
        mod.SHDR_SIZE,
        len(shdrs),
        0,
    )

    phdrs = [
        struct.pack(mod.PHDR_FMT, mod.PT_LOAD, 5, 0, 0, 0, total_size, total_size, p_align),
    ]
    if include_dynamic:
        phdrs.append(
            struct.pack(
                mod.PHDR_FMT,
                mod.PT_DYNAMIC,
                6,
                dynamic_off,
                dynamic_off,
                dynamic_off,
                len(dynamic_bytes),
                len(dynamic_bytes),
                8,
            )
        )

    out = bytearray()
    out.extend(ehdr)
    for ph in phdrs:
        out.extend(ph)
    out.extend(dynstr)
    out.extend(b"\x00" * dynsym_pad)
    out.extend(dynsym)
    if include_dynamic:
        out.extend(dynamic_bytes)
    out.extend(extra_bytes)
    out.extend(b"\x00" * sh_pad)
    out.extend(sh_bytes)
    return bytes(out)


class CheckAndroidElfTests(unittest.TestCase):
    def _write_temp(self, td: str, name: str, content: bytes) -> Path:
        p = Path(td) / name
        p.write_bytes(content)
        return p

    def test_valid_shared_library_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(
                    exports=(
                        "siren_abi_version",
                        "siren_status_name",
                        "Java_siren_Native_abiVersion",
                    )
                ),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertTrue(res.ok, res.errors)

    def test_valid_executable_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = self._write_temp(
                td,
                "siren-cli",
                build_synthetic_elf(soname=None, exports=("main",)),
            )
            res = mod.verify_elf_file(exe, "bin")
            self.assertTrue(res.ok, res.errors)

    def test_unexpected_export_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(exports=("siren_abi_version", "foo_leak")),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertFalse(res.ok)
            self.assertTrue(any("foo_leak" in e for e in res.errors), res.errors)

    def test_missing_required_export_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(exports=("siren_other",)),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertFalse(res.ok)
            self.assertTrue(any("siren_abi_version" in e for e in res.errors), res.errors)

    def test_missing_dynsym_fails_for_so(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(include_dynsym=False),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertFalse(res.ok)
            self.assertTrue(any(".dynsym" in e for e in res.errors), res.errors)

    def test_forbidden_needed_fails(self) -> None:
        for bad_lib in ("libcdsprpc.so", "libvulkan.so", "libc++_shared.so"):
            with self.subTest(bad_lib=bad_lib), tempfile.TemporaryDirectory() as td:
                so = self._write_temp(
                    td,
                    "libsiren.so",
                    build_synthetic_elf(needed=("libc.so", bad_lib)),
                )
                res = mod.verify_elf_file(so, "so")
                self.assertFalse(res.ok)
                self.assertTrue(any(bad_lib in e for e in res.errors), res.errors)

    def test_wrong_soname_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(soname="libwrong.so"),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertFalse(res.ok)
            self.assertTrue(any("DT_SONAME" in e for e in res.errors), res.errors)

    def test_4k_page_alignment_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(p_align=0x1000),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertFalse(res.ok)
            self.assertTrue(any("0x1000" in e for e in res.errors), res.errors)

    def test_embedded_local_path_fails(self) -> None:
        repo_leak = b"/" + b"srv" + b"/" + b"code" + b"/siren/crates/siren-abi/src/lib.rs"
        user_leak = b"/" + b"home" + b"/testuser/src/lib.rs"
        for label, payload in (("repo", repo_leak), ("user", user_leak)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                so = self._write_temp(
                    td,
                    "libsiren.so",
                    build_synthetic_elf(extra_bytes=payload),
                )
                res = mod.verify_elf_file(so, "so")
                self.assertFalse(res.ok)
                self.assertTrue(any("local path" in e for e in res.errors), res.errors)

    def test_custom_forbid_path_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(extra_bytes=b"/opt/private-build/artifact"),
            )
            res = mod.verify_elf_file(so, "so", forbid_paths=("/opt/private-build",))
            self.assertFalse(res.ok)
            self.assertTrue(any("/opt/private-build" in e for e in res.errors), res.errors)

    def test_wrong_machine_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(
                td,
                "libsiren.so",
                build_synthetic_elf(e_machine=62),
            )
            res = mod.verify_elf_file(so, "so")
            self.assertFalse(res.ok)
            self.assertTrue(any("EM_AARCH64" in e for e in res.errors), res.errors)

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = self._write_temp(td, "libsiren.so", build_synthetic_elf())
            exe = self._write_temp(
                td, "siren-cli", build_synthetic_elf(soname=None, exports=("main",))
            )
            self.assertEqual(mod.main(["--so", str(so), "--bin", str(exe)]), 0)

            bad = self._write_temp(
                td, "bad.so", build_synthetic_elf(needed=("libc.so", "libvulkan.so"))
            )
            self.assertEqual(mod.main(["--so", str(bad)]), 1)


if __name__ == "__main__":
    unittest.main()
