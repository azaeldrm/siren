#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Clean-room helper that appends a valid Hexagon SWIV section
# (sh_type = 0xD3574956, sh_size >= 16, starting with b"SWIV", 4-byte aligned)
# to an ELF32 little-endian Hexagon shared object without moving PT_LOAD segments.

from __future__ import annotations

import argparse
import struct
import sys

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFDATA2LSB = 1
SHT_STRTAB = 3
SHF_ALLOC = 0x2
SWIV_SHT = 0xD3574956
SWIV_NAME = b".swiv\x00"


def _align_up(value: int, align: int) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def add_swiv(src_path: str, dst_path: str) -> None:
    with open(src_path, "rb") as f:
        data = bytearray(f.read())

    if len(data) < 52 or data[:4] != ELF_MAGIC:
        raise RuntimeError(f"{src_path}: not a valid ELF file")
    if data[4] != ELFCLASS32 or data[5] != ELFDATA2LSB:
        raise RuntimeError(f"{src_path}: expected ELF32 little-endian")

    e_shoff = struct.unpack_from("<I", data, 32)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 46)
    if e_shentsize != 40 or e_shoff == 0 or e_shnum == 0:
        raise RuntimeError(f"{src_path}: unexpected ELF32 section header table")

    shdrs: list[list[int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        shdrs.append(list(struct.unpack_from("<IIIIIIIIII", data, off)))

    if any(sh[1] == SWIV_SHT for sh in shdrs):
        raise RuntimeError(f"{src_path}: SWIV section already present")

    # Append SWIV payload after current EOF, 4-byte aligned.
    # Leaving all existing section data untouched preserves PT_LOAD and PT_DYNAMIC offsets.
    while len(data) % 4 != 0:
        data.append(0)
    swiv_off = len(data)
    swiv_payload = b"SWIV" + struct.pack("<III", 1, 0, 0)
    data.extend(swiv_payload)

    # Relocate a copy of .shstrtab with ".swiv\0" appended (when non-allocated).
    swiv_name_off = 0
    if 0 < e_shstrndx < len(shdrs):
        shstr = shdrs[e_shstrndx]
        if shstr[1] == SHT_STRTAB and (shstr[2] & SHF_ALLOC) == 0:
            old_off, old_size = shstr[4], shstr[5]
            old_bytes = bytes(data[old_off : old_off + old_size])
            new_strtab_off = _align_up(len(data), 4)
            data.extend(b"\x00" * (new_strtab_off - len(data)))
            data.extend(old_bytes)
            if not old_bytes.endswith(b"\x00"):
                data.append(0)
            swiv_name_off = len(data) - new_strtab_off
            data.extend(SWIV_NAME)
            shstr[4] = new_strtab_off
            shstr[5] = len(data) - new_strtab_off

    # Append new SWIV section header table at EOF.
    new_shoff = _align_up(len(data), 4)
    data.extend(b"\x00" * (new_shoff - len(data)))

    swiv_shdr = [
        swiv_name_off,     # sh_name
        SWIV_SHT,          # sh_type
        0,                 # sh_flags
        0,                 # sh_addr
        swiv_off,          # sh_offset
        len(swiv_payload), # sh_size
        0,                 # sh_link
        0,                 # sh_info
        4,                 # sh_addralign
        0,                 # sh_entsize
    ]
    shdrs.append(swiv_shdr)

    for sh in shdrs:
        data.extend(struct.pack("<IIIIIIIIII", *sh))

    struct.pack_into("<I", data, 32, new_shoff)
    struct.pack_into("<H", data, 48, len(shdrs))

    with open(dst_path, "wb") as f:
        f.write(data)


def main() -> int:
    ap = argparse.ArgumentParser(description="Append Hexagon SWIV section to an ELF32 shared object.")
    ap.add_argument("-i", "--input", required=True, help="Input ELF32 shared object")
    ap.add_argument("-o", "--output", required=True, help="Output ELF32 shared object with SWIV")
    args = ap.parse_args()
    try:
        add_swiv(args.input, args.output)
    except RuntimeError as exc:
        print(f"add_swiv error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
