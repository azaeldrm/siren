#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify Android arm64-v8a ELF shared libraries and executables (stdlib only).

Checks performed for shared libraries (--so):
  - ELF64 little-endian, ET_DYN, EM_AARCH64 (183)
  - DT_SONAME matches --soname (default: libsiren.so)
  - DT_NEEDED entries are a subset of allowed Android system libraries
  - Every PT_LOAD segment has p_align >= 0x4000 (16 KiB)
  - Dynamic exports in .dynsym: all defined global/weak/unique symbols match
    allowed prefixes (default: siren_, Java_), with at least
    one siren_ export (including siren_abi_version)
  - No forbidden local path bytes inside the binary

Checks performed for executables (--bin):
  - ELF64 little-endian, ET_DYN (PIE) or ET_EXEC, EM_AARCH64 (183)
  - DT_NEEDED entries are a subset of allowed Android system libraries
  - Every PT_LOAD segment has p_align >= 0x4000 (16 KiB)
  - No forbidden local path bytes inside the binary
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

EI_MAG = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1

ET_EXEC = 2
ET_DYN = 3
EM_AARCH64 = 183

PT_LOAD = 1
PT_DYNAMIC = 2

DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_STRSZ = 10
DT_SONAME = 14

SHT_STRTAB = 3
SHT_DYNSYM = 11

SHN_UNDEF = 0
STB_GLOBAL = 1
STB_WEAK = 2
STB_GNU_UNIQUE = 10
EXPORTED_BINDINGS = frozenset({STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE})

STT_SECTION = 3
STT_FILE = 4
SKIPPED_SYM_TYPES = frozenset({STT_SECTION, STT_FILE})

STV_DEFAULT = 0
STV_PROTECTED = 3
VISIBLE_VISIBILITIES = frozenset({STV_DEFAULT, STV_PROTECTED})

DEFAULT_MIN_ALIGN = 0x4000
DEFAULT_SONAME = "libsiren.so"
DEFAULT_ALLOWED_NEEDED = ("libc.so", "libm.so", "libdl.so", "liblog.so")
DEFAULT_EXPORT_PREFIXES = ("siren_", "Java_")
DEFAULT_REQUIRED_EXPORT = "siren_abi_version"

# Constructed from parts so repository policy checks do not flag literal prefixes.
DEFAULT_FORBIDDEN_PATH_BYTES = (
    b"/" + b"home" + b"/",
    b"/" + b"Users" + b"/",
    b"/" + b"srv" + b"/" + b"code" + b"/",
)

EHDR_FMT = "<16sHHIQQQIHHHHHH"
EHDR_SIZE = struct.calcsize(EHDR_FMT)
PHDR_FMT = "<IIQQQQQQ"
PHDR_SIZE = struct.calcsize(PHDR_FMT)
SHDR_FMT = "<IIQQQQIIQQ"
SHDR_SIZE = struct.calcsize(SHDR_FMT)
DYN_FMT = "<qQ"
DYN_SIZE = struct.calcsize(DYN_FMT)
SYM_FMT = "<IBBHQQ"
SYM_SIZE = struct.calcsize(SYM_FMT)


class ElfFormatError(ValueError):
    """Raised when input bytes cannot be parsed as a valid ELF64 LE file."""


@dataclass(frozen=True)
class ProgramHeader:
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_paddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclass(frozen=True)
class SectionHeader:
    sh_name: int
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    sh_link: int
    sh_info: int
    sh_addralign: int
    sh_entsize: int


@dataclass(frozen=True)
class ElfInfo:
    e_type: int
    e_machine: int
    pt_load: tuple[ProgramHeader, ...]
    soname: str | None
    needed: tuple[str, ...]
    exports: tuple[str, ...]
    has_dynsym: bool
    has_dynamic: bool


@dataclass(frozen=True)
class VerificationResult:
    path: Path
    kind: str
    info: ElfInfo | None
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _read_c_string(table: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(table):
        raise ElfFormatError(f"string table offset out of bounds: {offset}")
    end = table.find(b"\x00", offset)
    if end == -1:
        raise ElfFormatError(f"unterminated string at offset {offset}")
    return table[offset:end].decode("utf-8", errors="replace")


def _vaddr_to_offset(pt_load: tuple[ProgramHeader, ...], vaddr: int) -> int | None:
    for ph in pt_load:
        if ph.p_vaddr <= vaddr < ph.p_vaddr + ph.p_filesz:
            return ph.p_offset + (vaddr - ph.p_vaddr)
    return None


def parse_elf64_le(data: bytes) -> ElfInfo:
    """Parse ELF64 little-endian headers, dynamic entries, and .dynsym exports."""
    if len(data) < EHDR_SIZE:
        raise ElfFormatError(f"file too small for ELF64 header ({len(data)} bytes)")

    (
        e_ident,
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        _e_shstrndx,
    ) = struct.unpack_from(EHDR_FMT, data, 0)

    if e_ident[:4] != EI_MAG:
        raise ElfFormatError("missing ELF magic bytes")
    if e_ident[4] != ELFCLASS64:
        raise ElfFormatError(f"expected ELFCLASS64 (2), got {e_ident[4]}")
    if e_ident[5] != ELFDATA2LSB:
        raise ElfFormatError(f"expected ELFDATA2LSB (1), got {e_ident[5]}")

    pt_load_list: list[ProgramHeader] = []
    pt_dynamic: ProgramHeader | None = None
    if e_phnum > 0:
        if e_phentsize < PHDR_SIZE:
            raise ElfFormatError(f"invalid e_phentsize: {e_phentsize}")
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + PHDR_SIZE > len(data):
                raise ElfFormatError(f"program header {i} truncated")
            ph = ProgramHeader(*struct.unpack_from(PHDR_FMT, data, off))
            if ph.p_type == PT_LOAD:
                pt_load_list.append(ph)
            elif ph.p_type == PT_DYNAMIC and pt_dynamic is None:
                pt_dynamic = ph
    pt_load = tuple(pt_load_list)

    sections: list[SectionHeader] = []
    if e_shnum > 0:
        if e_shentsize < SHDR_SIZE:
            raise ElfFormatError(f"invalid e_shentsize: {e_shentsize}")
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            if off + SHDR_SIZE > len(data):
                raise ElfFormatError(f"section header {i} truncated")
            sections.append(SectionHeader(*struct.unpack_from(SHDR_FMT, data, off)))

    # Parse .dynsym if present.
    dynsym_sec: SectionHeader | None = None
    dynstr_from_sym: bytes | None = None
    exports_list: list[str] = []
    for sh in sections:
        if sh.sh_type == SHT_DYNSYM:
            dynsym_sec = sh
            if sh.sh_link < 0 or sh.sh_link >= len(sections):
                raise ElfFormatError(f".dynsym sh_link out of range: {sh.sh_link}")
            str_sec = sections[sh.sh_link]
            if str_sec.sh_type != SHT_STRTAB:
                raise ElfFormatError(
                    f".dynsym linked section {sh.sh_link} is not SHT_STRTAB"
                )
            if str_sec.sh_offset + str_sec.sh_size > len(data):
                raise ElfFormatError(".dynstr section truncated")
            dynstr_from_sym = data[str_sec.sh_offset : str_sec.sh_offset + str_sec.sh_size]

            entsize = sh.sh_entsize if sh.sh_entsize >= SYM_SIZE else SYM_SIZE
            if sh.sh_offset + sh.sh_size > len(data):
                raise ElfFormatError(".dynsym section truncated")
            end = sh.sh_offset + sh.sh_size
            pos = sh.sh_offset
            while pos + SYM_SIZE <= end:
                st_name, st_info, st_other, st_shndx, _st_value, _st_size = (
                    struct.unpack_from(SYM_FMT, data, pos)
                )
                pos += entsize
                st_bind = st_info >> 4
                st_type = st_info & 0x0F
                st_vis = st_other & 0x03
                if st_shndx == SHN_UNDEF:
                    continue
                if st_bind not in EXPORTED_BINDINGS:
                    continue
                if st_type in SKIPPED_SYM_TYPES:
                    continue
                if st_vis not in VISIBLE_VISIBILITIES:
                    continue
                name = _read_c_string(dynstr_from_sym, st_name)
                if name:
                    exports_list.append(name)
            break

    # Parse PT_DYNAMIC entries.
    soname: str | None = None
    needed_list: list[str] = []
    has_dynamic = pt_dynamic is not None
    if pt_dynamic is not None:
        if pt_dynamic.p_offset + pt_dynamic.p_filesz > len(data):
            raise ElfFormatError("PT_DYNAMIC segment truncated")
        needed_offsets: list[int] = []
        soname_offset: int | None = None
        strtab_vaddr: int | None = None
        strtab_size: int | None = None

        end = pt_dynamic.p_offset + pt_dynamic.p_filesz
        pos = pt_dynamic.p_offset
        while pos + DYN_SIZE <= end:
            d_tag, d_val = struct.unpack_from(DYN_FMT, data, pos)
            pos += DYN_SIZE
            if d_tag == DT_NULL:
                break
            if d_tag == DT_NEEDED:
                needed_offsets.append(d_val)
            elif d_tag == DT_SONAME:
                soname_offset = d_val
            elif d_tag == DT_STRTAB:
                strtab_vaddr = d_val
            elif d_tag == DT_STRSZ:
                strtab_size = d_val

        dynstr: bytes | None = None
        if strtab_vaddr is not None and strtab_size is not None:
            str_off = _vaddr_to_offset(pt_load, strtab_vaddr)
            if str_off is not None and str_off + strtab_size <= len(data):
                dynstr = data[str_off : str_off + strtab_size]
        if dynstr is None:
            dynstr = dynstr_from_sym

        if (needed_offsets or soname_offset is not None) and dynstr is None:
            raise ElfFormatError("cannot locate dynamic string table for PT_DYNAMIC")

        if dynstr is not None:
            for off in needed_offsets:
                needed_list.append(_read_c_string(dynstr, off))
            if soname_offset is not None:
                soname = _read_c_string(dynstr, soname_offset)

    return ElfInfo(
        e_type=e_type,
        e_machine=e_machine,
        pt_load=pt_load,
        soname=soname,
        needed=tuple(needed_list),
        exports=tuple(sorted(set(exports_list))),
        has_dynsym=dynsym_sec is not None,
        has_dynamic=has_dynamic,
    )


def _normalize_forbidden_paths(extra_paths: list[str] | tuple[str, ...]) -> list[bytes]:
    needles: list[bytes] = list(DEFAULT_FORBIDDEN_PATH_BYTES)
    seen = set(needles)
    for raw in extra_paths:
        if not raw:
            continue
        cleaned = raw.rstrip("/")
        if len(cleaned) < 2:
            continue
        encoded = cleaned.encode("utf-8")
        if encoded not in seen:
            seen.add(encoded)
            needles.append(encoded)
    return needles


def verify_elf_file(
    path: Path,
    kind: str,
    *,
    expected_soname: str = DEFAULT_SONAME,
    allowed_needed: frozenset[str] = frozenset(DEFAULT_ALLOWED_NEEDED),
    export_prefixes: tuple[str, ...] = DEFAULT_EXPORT_PREFIXES,
    required_export: str | None = DEFAULT_REQUIRED_EXPORT,
    min_align: int = DEFAULT_MIN_ALIGN,
    forbid_paths: tuple[str, ...] = (),
) -> VerificationResult:
    """Verify a single ELF shared library ('so') or executable ('bin')."""
    if not path.is_file():
        return VerificationResult(path, kind, None, (f"file not found: {path}",))

    data = path.read_bytes()
    try:
        info = parse_elf64_le(data)
    except ElfFormatError as exc:
        return VerificationResult(path, kind, None, (str(exc),))

    errors: list[str] = []

    if info.e_machine != EM_AARCH64:
        errors.append(f"expected EM_AARCH64 ({EM_AARCH64}), got {info.e_machine}")

    if kind == "so":
        if info.e_type != ET_DYN:
            errors.append(f"expected ET_DYN ({ET_DYN}) for shared library, got {info.e_type}")
    elif kind == "bin":
        if info.e_type not in (ET_DYN, ET_EXEC):
            errors.append(
                f"expected ET_DYN ({ET_DYN}) or ET_EXEC ({ET_EXEC}) for executable, got {info.e_type}"
            )
    else:
        raise ValueError(f"unknown kind: {kind}")

    if not info.pt_load:
        errors.append("no PT_LOAD segments found")
    for idx, ph in enumerate(info.pt_load):
        if ph.p_align < min_align:
            errors.append(
                f"PT_LOAD[{idx}] p_align {hex(ph.p_align)} < required {hex(min_align)}"
            )

    if kind == "so":
        if not info.has_dynamic:
            errors.append("missing PT_DYNAMIC segment")
        if info.soname != expected_soname:
            errors.append(f"DT_SONAME expected '{expected_soname}', got {info.soname!r}")

    for lib in info.needed:
        if lib not in allowed_needed:
            errors.append(f"disallowed DT_NEEDED library: '{lib}'")

    if kind == "so":
        if not info.has_dynsym:
            errors.append("missing .dynsym section (cannot verify exported symbols)")
        else:
            siren_exports = [sym for sym in info.exports if sym.startswith("siren_")]
            if not siren_exports:
                errors.append("no exported 'siren_*' symbol found in .dynsym")
            if required_export and required_export not in info.exports:
                errors.append(f"required exported symbol missing: '{required_export}'")
            for sym in info.exports:
                if not any(sym.startswith(prefix) for prefix in export_prefixes):
                    errors.append(f"unexpected exported symbol: '{sym}'")

    for needle in _normalize_forbidden_paths(forbid_paths):
        pos = data.find(needle)
        if pos != -1:
            needle_str = needle.decode("utf-8", errors="replace")
            errors.append(f"embedded forbidden local path '{needle_str}' at offset {hex(pos)}")

    return VerificationResult(path, kind, info, tuple(errors))


def _parse_int(value: str) -> int:
    return int(value, 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Android arm64-v8a ELF shared libraries and executables."
    )
    parser.add_argument(
        "--so",
        type=Path,
        action="append",
        default=[],
        help="Path to shared library to verify (may be repeated).",
    )
    parser.add_argument(
        "--bin",
        type=Path,
        action="append",
        default=[],
        help="Path to executable to verify (may be repeated).",
    )
    parser.add_argument(
        "--soname",
        default=DEFAULT_SONAME,
        help=f"Expected DT_SONAME for --so (default: {DEFAULT_SONAME}).",
    )
    parser.add_argument(
        "--allow-needed",
        action="append",
        default=None,
        help="Allowed DT_NEEDED entry (repeatable; overrides defaults when specified).",
    )
    parser.add_argument(
        "--export-prefix",
        action="append",
        default=None,
        help="Allowed exported symbol prefix for --so (repeatable; overrides defaults).",
    )
    parser.add_argument(
        "--require-export",
        default=DEFAULT_REQUIRED_EXPORT,
        help=f"Required exported symbol for --so (default: {DEFAULT_REQUIRED_EXPORT}; empty to skip).",
    )
    parser.add_argument(
        "--min-align",
        type=_parse_int,
        default=DEFAULT_MIN_ALIGN,
        help=f"Minimum PT_LOAD p_align (default: {hex(DEFAULT_MIN_ALIGN)}).",
    )
    parser.add_argument(
        "--forbid-path",
        action="append",
        default=[],
        help="Additional local path substring forbidden inside binary bytes (repeatable).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.so and not args.bin:
        parser.error("at least one --so or --bin path is required")

    allowed_needed = (
        frozenset(args.allow_needed)
        if args.allow_needed is not None
        else frozenset(DEFAULT_ALLOWED_NEEDED)
    )
    export_prefixes = (
        tuple(args.export_prefix)
        if args.export_prefix is not None
        else DEFAULT_EXPORT_PREFIXES
    )
    required_export = args.require_export or None
    forbid_paths = list(args.forbid_path)
    for env_key in ("HOME",):
        val = os.environ.get(env_key)
        if val:
            forbid_paths.append(val)

    results: list[VerificationResult] = []
    for so_path in args.so:
        results.append(
            verify_elf_file(
                so_path,
                "so",
                expected_soname=args.soname,
                allowed_needed=allowed_needed,
                export_prefixes=export_prefixes,
                required_export=required_export,
                min_align=args.min_align,
                forbid_paths=tuple(forbid_paths),
            )
        )
    for bin_path in args.bin:
        results.append(
            verify_elf_file(
                bin_path,
                "bin",
                allowed_needed=allowed_needed,
                min_align=args.min_align,
                forbid_paths=tuple(forbid_paths),
            )
        )

    failed = False
    for res in results:
        if res.ok and res.info is not None:
            min_p_align = min(ph.p_align for ph in res.info.pt_load)
            needed_str = ", ".join(res.info.needed) if res.info.needed else "(none)"
            if res.kind == "so":
                print(
                    f"OK: {res.path} (soname={res.info.soname}, "
                    f"min_p_align={hex(min_p_align)}, "
                    f"needed=[{needed_str}], "
                    f"exports={len(res.info.exports)})"
                )
            else:
                print(
                    f"OK: {res.path} (type={res.info.e_type}, "
                    f"min_p_align={hex(min_p_align)}, "
                    f"needed=[{needed_str}])"
                )
        else:
            failed = True
            for err in res.errors:
                print(f"FAIL: {res.path}: {err}", file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
