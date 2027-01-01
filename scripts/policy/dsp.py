"""DSP interface policy rules: dsp-lib-name, dsp-exports, dsp-wire-match, dsp-provenance."""

from __future__ import annotations

import ast
import operator
import re
from pathlib import Path, PurePosixPath

from .abi import _parse_version_script, _strip_c_comments
from .repo import (
    POLICY_EXPLANATION_RE,
    Violation,
    is_policy_self,
    logical_lines,
    mask_rust_text,
    read_text_cached,
    read_text_if_text,
    strip_cfg_test_ranges,
)

RULE_DSP_LIB_NAME = "dsp-lib-name"
RULE_DSP_EXPORTS = "dsp-exports"
RULE_DSP_WIRE_MATCH = "dsp-wire-match"
RULE_DSP_PROVENANCE = "dsp-provenance"

RULES = (
    RULE_DSP_LIB_NAME,
    RULE_DSP_EXPORTS,
    RULE_DSP_WIRE_MATCH,
    RULE_DSP_PROVENANCE,
)

EXPECTED_DSP_EXPORT = "siren_dsp_skel_handle_invoke"
REQUIRED_WIRE_CONSTANTS = ("SIREN_DSP_MAGIC", "SIREN_DSP_WIRE_VER")

BUILD_HEXAGON_REL = "scripts/build-hexagon.sh"
CHECK_ELF_REL = "dsp/check_dsp_elf.py"
EXPORTS_MAP_REL = "dsp/exports.map"
SKEL_C_REL = "dsp/siren_dsp_skel.c"
WIRE_H_REL = "dsp/siren_wire.h"
WIRE_RS_REL = "crates/siren-hexagon/src/wire.rs"
FASTRPC_RS_REL = "crates/siren-hexagon/src/fastrpc.rs"
HMX_UTILS_REL = "dsp/include/hmx-utils.h"

LIB_NAME_SCAN_PREFIXES = (
    "dsp/",
    "scripts/",
    "crates/siren-hexagon/src/",
    "android-core/",
)

_BUILD_SONAME_RE = re.compile(
    r"libsiren-htp-(?:\$\{dsp_version\}|\$dsp_version|v[0-9a-z_]+)\.so\b"
)
_CHECK_ELF_LIB_RE = re.compile(r"libsiren-htp-v(?:[0-9a-z_]+|\*)\.so\b")
_FASTRPC_LIB_RE = re.compile(r"libsiren-htp-v\{[A-Za-z_][A-Za-z0-9_]*\}\.so\b")
_ANY_HTP_SO_RE = re.compile(
    r"\blib([a-z0-9_-]+)-htp(?:-[a-z0-9._-]+)?\.so(?:\.\d+)*\b",
    re.IGNORECASE,
)
_FOREIGN_CDSP_SKEL_RE = re.compile(
    r"\blibcdsp_skel[a-z0-9._-]*\.so(?:\.\d+)*\b",
    re.IGNORECASE,
)

_SKEL_DEF_RE = re.compile(
    r"\bint\s+" + re.escape(EXPECTED_DSP_EXPORT) + r"\s*\([^;]*\)\s*\{",
    re.DOTALL,
)
_CHECK_ELF_EXPORT_DEFAULT_RE = re.compile(
    r'add_argument\s*\(\s*["\']--export["\'][^)]*default\s*=\s*["\']'
    + re.escape(EXPECTED_DSP_EXPORT)
    + r'["\']',
    re.DOTALL,
)
_FASTRPC_URI_RE = re.compile(
    r"file:///.*\?" + re.escape(EXPECTED_DSP_EXPORT) + r"(?:&|$)"
)

_C_DEFINE_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+(SIREN_[A-Z0-9_]+)[ \t]+([^\r\n]+)$",
    re.MULTILINE,
)
_C_ENUM_RE = re.compile(
    r"\b(?:typedef[ \t]+)?enum(?:\s+\w+)?\s*\{([^}]*)\}(?:\s*\w+)?\s*;"
)
_C_STATIC_ASSERT_SIZE_RE = re.compile(
    r"_Static_assert\s*\(\s*sizeof\s*\(\s*(Siren\w+)\s*\)\s*==\s*([^,)]+)\s*,",
)
_C_STRUCT_RE = re.compile(
    r"\btypedef\s+struct(?:\s+\w+)?\s*\{([^}]*)\}\s*(Siren\w+)\s*;",
    re.DOTALL,
)
_C_CAST_RE = re.compile(r"\(\s*(?:(?:u?int(?:8|16|32|64)_t)|(?:unsigned\s+)?(?:int|long|short|char))\s*\)")
_C_INT_SUFFIX_RE = re.compile(r"\b(0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)(?:[uUlL]+)\b")

_RUST_CONST_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?const\s+(SIREN_[A-Z0-9_]+)\s*:\s*[^=]+=\s*([^;]+);"
)
_RUST_STRUCT_RE = re.compile(
    r"#\[\s*repr\s*\(\s*C\s*\)\s*\](?:\s*#\[[^\]]*\])*\s*(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+(Siren\w+)\s*\{([^}]*)\}",
    re.DOTALL,
)

_C_TYPE_MAP: dict[str, str] = {
    "uint8_t": "u8",
    "int8_t": "i8",
    "unsigned char": "u8",
    "signed char": "i8",
    "uint16_t": "u16",
    "int16_t": "i16",
    "unsigned short": "u16",
    "short": "i16",
    "uint32_t": "u32",
    "int32_t": "i32",
    "unsigned int": "u32",
    "int": "i32",
    "uint64_t": "u64",
    "int64_t": "i64",
    "float": "f32",
    "double": "f64",
}
_RUST_SIZE_ASSERT_RE = re.compile(
    r"\bassert!\s*\(\s*(?:(?:std|core)::mem::)?size_of::<\s*(Siren\w+)\s*>\s*\(\s*\)\s*==\s*([^)]+)\s*\)"
)
_RUST_SIZE_ASSERT_EQ_RE = re.compile(
    r"\bassert_eq!\s*\(\s*(?:(?:std|core)::mem::)?size_of::<\s*(Siren\w+)\s*>\s*\(\s*\)\s*,\s*([^,)]+)(?:,[^)]*)?\)"
)
_RUST_INT_SUFFIX_RE = re.compile(
    r"\b(0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[0-9_]*)(?:_?(?:u|i)(?:8|16|32|64|128|size))\b"
)

_DSP_CODE_EXTS = frozenset({".c", ".h", ".inc", ".ld", ".py", ".sh"})
_DSP_ALLOWLIST_EXTS = frozenset({".txt"})
_DSP_EXEMPT_NAMES = frozenset({"README.md", "exports.map"})
_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*\S+")

_PROPRIETARY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Qualcomm Technologies", re.compile(r"\bQualcomm\s+Technologies\b", re.IGNORECASE)),
    ("All Rights Reserved", re.compile(r"\bAll\s+Rights\s+Reserved\b", re.IGNORECASE)),
    ("Proprietary", re.compile(r"\bProprietary\b", re.IGNORECASE)),
    ("Confidential", re.compile(r"\bConfidential\b", re.IGNORECASE)),
)
_HMX_PROVENANCE_RE = re.compile(
    r"\b(?:clean[- ]room|adapted\s+from|sources?:|xnnpack|llvm|bsd-3|apache-2\.0|mit)\b",
    re.IGNORECASE,
)
_HMX_FORBIDDEN_PROVENANCE_RE = re.compile(
    r"\b(?:qualcomm\s+(?:hexagon\s+)?sdk|hexagon_sdk|ggml|llama\.cpp)\b",
    re.IGNORECASE,
)

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}


def _eval_int_expr(raw: str, env: dict[str, int]) -> int | None:
    expr = raw.strip()
    if not expr:
        return None
    # Strip trailing C-style line continuations or simple integer casts.
    expr = re.sub(r"\\\s*\n", " ", expr).strip()
    expr = _C_CAST_RE.sub("", expr).strip()
    # Normalize Rust numeric separators and integer suffixes; normalize C suffixes.
    expr = _RUST_INT_SUFFIX_RE.sub(lambda m: m.group(1).replace("_", ""), expr)
    expr = _C_INT_SUFFIX_RE.sub(lambda m: m.group(1), expr)
    # Remove remaining underscores inside numeric literals (e.g. 0x5349_524E).
    expr = re.sub(
        r"\b(0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[0-9_]*)\b",
        lambda m: m.group(1).replace("_", ""),
        expr,
    )
    # Integer division in C/Rust maps to Python floor division for non-negative values.
    expr = re.sub(r"(?<!/)/(?!/)", "//", expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> int | None:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            val = _walk(node.operand)
            if val is None:
                return None
            return _UNARY_OPS[type(node.op)](val)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _walk(node.left)
            right = _walk(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.LShift) and (right < 0 or right > 64):
                return None
            if isinstance(node.op, ast.RShift) and right < 0:
                return None
            if isinstance(node.op, ast.FloorDiv) and right == 0:
                return None
            return _BIN_OPS[type(node.op)](left, right)
        return None

    return _walk(tree)


def _read(root: Path, rel: str, cache: dict[str, str | None] | None) -> str | None:
    if cache is not None:
        return read_text_cached(root, rel, cache)
    p = root / rel
    return read_text_if_text(p) if p.is_file() else None


def _strip_hash_comments(text: str) -> str:
    return "\n".join(
        "" if line.lstrip().startswith("#") else line
        for line in text.splitlines()
    )


def _has_dsp_subsystem(files: list[str]) -> bool:
    return any(rel.startswith("dsp/") or rel == FASTRPC_RS_REL for rel in files)


def _check_lib_name(
    root: Path,
    files: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None,
) -> None:
    has_dsp = _has_dsp_subsystem(files)

    build_text = _read(root, BUILD_HEXAGON_REL, cache)
    if build_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_LIB_NAME, BUILD_HEXAGON_REL, "missing Hexagon DSP build script")
            )
    elif not _BUILD_SONAME_RE.search(_strip_hash_comments(build_text)):
        violations.append(
            Violation(
                RULE_DSP_LIB_NAME,
                BUILD_HEXAGON_REL,
                "must build libsiren-htp-${dsp_version}.so (or libsiren-htp-v*.so)",
            )
        )

    elf_text = _read(root, CHECK_ELF_REL, cache)
    if elf_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_LIB_NAME, CHECK_ELF_REL, "missing DSP ELF verification script")
            )
    elif not _CHECK_ELF_LIB_RE.search(elf_text):
        violations.append(
            Violation(
                RULE_DSP_LIB_NAME,
                CHECK_ELF_REL,
                "must expect libsiren-htp-v*.so",
            )
        )

    fastrpc_text = _read(root, FASTRPC_RS_REL, cache)
    if fastrpc_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_LIB_NAME, FASTRPC_RS_REL, "missing FastRPC host loader")
            )
    elif not _FASTRPC_LIB_RE.search(fastrpc_text):
        violations.append(
            Violation(
                RULE_DSP_LIB_NAME,
                FASTRPC_RS_REL,
                "must construct libsiren-htp-v{arch}.so",
            )
        )

    for rel in files:
        if is_policy_self(rel) or not rel.startswith(LIB_NAME_SCAN_PREFIXES):
            continue
        text = _read(root, rel, cache)
        if text is None:
            continue
        is_md = PurePosixPath(rel).suffix.lower() == ".md"
        for idx, line in enumerate(text.splitlines(), start=1):
            if is_md and POLICY_EXPLANATION_RE.search(line):
                continue
            for m in _ANY_HTP_SO_RE.finditer(line):
                if m.group(1).lower() != "siren":
                    violations.append(
                        Violation(
                            RULE_DSP_LIB_NAME,
                            rel,
                            f"line {idx}: foreign HTP skeleton library name '{m.group(0)}'",
                        )
                    )
            m_skel = _FOREIGN_CDSP_SKEL_RE.search(line)
            if m_skel is not None:
                violations.append(
                    Violation(
                        RULE_DSP_LIB_NAME,
                        rel,
                        f"line {idx}: foreign CDSP skeleton library name '{m_skel.group(0)}'",
                    )
                )


def _check_exports(
    root: Path,
    files: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None,
) -> None:
    has_dsp = _has_dsp_subsystem(files)

    map_text = _read(root, EXPORTS_MAP_REL, cache)
    if map_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_EXPORTS, EXPORTS_MAP_REL, "missing DSP symbol version script")
            )
    else:
        globals_list, has_local_star = _parse_version_script(map_text)
        if globals_list != [EXPECTED_DSP_EXPORT]:
            violations.append(
                Violation(
                    RULE_DSP_EXPORTS,
                    EXPORTS_MAP_REL,
                    f"global: must export ONLY '{EXPECTED_DSP_EXPORT}', got {globals_list}",
                )
            )
        if not has_local_star:
            violations.append(
                Violation(
                    RULE_DSP_EXPORTS,
                    EXPORTS_MAP_REL,
                    "missing 'local: *;' to hide internal DSP symbols",
                )
            )

    skel_text = _read(root, SKEL_C_REL, cache)
    if skel_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_EXPORTS, SKEL_C_REL, "missing DSP skeleton entrypoint C file")
            )
    else:
        clean_skel = _strip_c_comments(skel_text)
        if not _SKEL_DEF_RE.search(clean_skel):
            violations.append(
                Violation(
                    RULE_DSP_EXPORTS,
                    SKEL_C_REL,
                    f"missing definition of '{EXPECTED_DSP_EXPORT}'",
                )
            )

    elf_text = _read(root, CHECK_ELF_REL, cache)
    if elf_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_EXPORTS, CHECK_ELF_REL, "missing DSP ELF verification script")
            )
    elif not _CHECK_ELF_EXPORT_DEFAULT_RE.search(elf_text):
        violations.append(
            Violation(
                RULE_DSP_EXPORTS,
                CHECK_ELF_REL,
                f"--export must default to '{EXPECTED_DSP_EXPORT}'",
            )
        )

    build_text = _read(root, BUILD_HEXAGON_REL, cache)
    if build_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_EXPORTS, BUILD_HEXAGON_REL, "missing Hexagon DSP build script")
            )
    else:
        has_version_script = False
        has_export_flag = False
        for _ln, logical in logical_lines(build_text):
            stripped = logical.lstrip()
            if stripped.startswith("#"):
                continue
            if "--version-script" in logical and "exports.map" in logical:
                has_version_script = True
            if re.search(r"--export\s+" + re.escape(EXPECTED_DSP_EXPORT) + r"(?:\s|$)", logical):
                has_export_flag = True
        if not has_version_script:
            violations.append(
                Violation(
                    RULE_DSP_EXPORTS,
                    BUILD_HEXAGON_REL,
                    "missing '--version-script' referencing exports.map",
                )
            )
        if not has_export_flag:
            violations.append(
                Violation(
                    RULE_DSP_EXPORTS,
                    BUILD_HEXAGON_REL,
                    f"missing '--export {EXPECTED_DSP_EXPORT}'",
                )
            )

    fastrpc_text = _read(root, FASTRPC_RS_REL, cache)
    if fastrpc_text is None:
        if has_dsp:
            violations.append(
                Violation(RULE_DSP_EXPORTS, FASTRPC_RS_REL, "missing FastRPC host loader")
            )
    else:
        code_masked, string_literals = mask_rust_text(fastrpc_text)
        test_lines = strip_cfg_test_ranges(code_masked)
        has_uri = any(
            ln not in test_lines and _FASTRPC_URI_RE.search(lit)
            for ln, lit in string_literals
        )
        if not has_uri:
            violations.append(
                Violation(
                    RULE_DSP_EXPORTS,
                    FASTRPC_RS_REL,
                    f"FastRPC skeleton URI must invoke '{EXPECTED_DSP_EXPORT}'",
                )
            )


def _parse_c_struct_fields(body: str, constants: dict[str, int]) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = []
    for raw_stmt in body.split(";"):
        stmt = " ".join(raw_stmt.strip().split())
        if not stmt:
            continue
        m_arr = re.match(r"^(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]$", stmt)
        if m_arr is not None:
            raw_ty, name, count_s = m_arr.group(1).strip(), m_arr.group(2), m_arr.group(3)
            base_ty = _C_TYPE_MAP.get(raw_ty, raw_ty)
            count = _eval_int_expr(count_s, constants)
            ty = f"[{base_ty}; {count}]" if count is not None else f"[{base_ty}; {count_s.strip()}]"
            fields.append((name, ty))
            continue
        m_plain = re.match(r"^(.+?)\s+([A-Za-z_]\w*)$", stmt)
        if m_plain is not None:
            raw_ty, name = m_plain.group(1).strip(), m_plain.group(2)
            fields.append((name, _C_TYPE_MAP.get(raw_ty, raw_ty)))
    return fields


def _parse_rust_struct_fields(body: str, constants: dict[str, int]) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = []
    for raw_item in body.split(","):
        item = " ".join(raw_item.strip().split())
        if not item:
            continue
        item = re.sub(r"^(?:pub(?:\s*\([^)]*\))?\s+)", "", item)
        if ":" not in item:
            continue
        name, raw_ty = (part.strip() for part in item.split(":", 1))
        m_arr = re.match(r"^\[\s*([A-Za-z_]\w*)\s*;\s*([^\]]+)\s*\]$", raw_ty)
        if m_arr is not None:
            base_ty, count_s = m_arr.group(1), m_arr.group(2)
            count = _eval_int_expr(count_s, constants)
            ty = f"[{base_ty}; {count}]" if count is not None else f"[{base_ty}; {count_s.strip()}]"
            fields.append((name, ty))
        else:
            fields.append((name, raw_ty))
    return fields


def _parse_c_wire(
    text: str,
) -> tuple[dict[str, int], dict[str, int], dict[str, list[tuple[str, str]]]]:
    clean = _strip_c_comments(text)
    constants: dict[str, int] = {}
    for m in _C_DEFINE_RE.finditer(clean):
        name = m.group(1)
        rhs = m.group(2).strip()
        if not rhs:
            continue
        val = _eval_int_expr(rhs, constants)
        if val is not None:
            constants[name] = val

    for m in _C_ENUM_RE.finditer(clean):
        next_val: int | None = 0
        for item in m.group(1).split(","):
            entry = item.strip()
            if not entry:
                continue
            if "=" in entry:
                name, val_s = entry.split("=", 1)
                name = name.strip()
                val = _eval_int_expr(val_s, constants)
                if val is None:
                    next_val = None
                    continue
            else:
                name = entry
                if next_val is None:
                    continue
                val = next_val
            if name.startswith("SIREN_"):
                constants[name] = val
            next_val = val + 1

    sizes: dict[str, int] = {}
    for m in _C_STATIC_ASSERT_SIZE_RE.finditer(clean):
        val = _eval_int_expr(m.group(2), constants)
        if val is not None:
            sizes[m.group(1)] = val

    structs: dict[str, list[tuple[str, str]]] = {}
    for m in _C_STRUCT_RE.finditer(clean):
        structs[m.group(2)] = _parse_c_struct_fields(m.group(1), constants)

    return constants, sizes, structs


def _parse_rust_wire(
    text: str,
) -> tuple[dict[str, int], dict[str, int], dict[str, list[tuple[str, str]]]]:
    clean, _strings = mask_rust_text(text)
    constants: dict[str, int] = {}
    for m in _RUST_CONST_RE.finditer(clean):
        name = m.group(1)
        val = _eval_int_expr(m.group(2), constants)
        if val is not None:
            constants[name] = val

    sizes: dict[str, int] = {}
    for m in _RUST_SIZE_ASSERT_RE.finditer(clean):
        val = _eval_int_expr(m.group(2), constants)
        if val is not None:
            sizes[m.group(1)] = val
    for m in _RUST_SIZE_ASSERT_EQ_RE.finditer(clean):
        val = _eval_int_expr(m.group(2), constants)
        if val is not None:
            sizes[m.group(1)] = val

    structs: dict[str, list[tuple[str, str]]] = {}
    for m in _RUST_STRUCT_RE.finditer(clean):
        structs[m.group(1)] = _parse_rust_struct_fields(m.group(2), constants)

    return constants, sizes, structs


def _check_wire_match(
    root: Path,
    violations: list[Violation],
    cache: dict[str, str | None] | None,
) -> None:
    c_text = _read(root, WIRE_H_REL, cache)
    rs_text = _read(root, WIRE_RS_REL, cache)
    if c_text is None and rs_text is None:
        return
    if c_text is None:
        violations.append(
            Violation(RULE_DSP_WIRE_MATCH, WIRE_H_REL, f"missing C wire header matching {WIRE_RS_REL}")
        )
        return
    if rs_text is None:
        violations.append(
            Violation(RULE_DSP_WIRE_MATCH, WIRE_RS_REL, f"missing Rust wire module matching {WIRE_H_REL}")
        )
        return

    c_consts, c_sizes, c_structs = _parse_c_wire(c_text)
    rs_consts, rs_sizes, rs_structs = _parse_rust_wire(rs_text)

    for req in REQUIRED_WIRE_CONSTANTS:
        if req not in c_consts:
            violations.append(
                Violation(RULE_DSP_WIRE_MATCH, WIRE_H_REL, f"required constant '{req}' missing")
            )
        if req not in rs_consts:
            violations.append(
                Violation(RULE_DSP_WIRE_MATCH, WIRE_RS_REL, f"required constant '{req}' missing")
            )

    for name in sorted(set(c_consts) - set(rs_consts)):
        violations.append(
            Violation(
                RULE_DSP_WIRE_MATCH,
                WIRE_RS_REL,
                f"constant/enum '{name}' missing from Rust (C={c_consts[name]})",
            )
        )
    for name in sorted(set(rs_consts) - set(c_consts)):
        violations.append(
            Violation(
                RULE_DSP_WIRE_MATCH,
                WIRE_H_REL,
                f"constant/enum '{name}' missing from C header (Rust={rs_consts[name]})",
            )
        )
    for name in sorted(set(c_consts) & set(rs_consts)):
        if c_consts[name] != rs_consts[name]:
            violations.append(
                Violation(
                    RULE_DSP_WIRE_MATCH,
                    WIRE_RS_REL,
                    f"constant '{name}' value mismatch: C={c_consts[name]} Rust={rs_consts[name]}",
                )
            )

    for sname in sorted(set(c_sizes) - set(rs_sizes)):
        violations.append(
            Violation(
                RULE_DSP_WIRE_MATCH,
                WIRE_RS_REL,
                f"struct '{sname}' size assertion missing from Rust (C={c_sizes[sname]})",
            )
        )
    for sname in sorted(set(rs_sizes) - set(c_sizes)):
        violations.append(
            Violation(
                RULE_DSP_WIRE_MATCH,
                WIRE_H_REL,
                f"struct '{sname}' _Static_assert(sizeof) missing from C header (Rust={rs_sizes[sname]})",
            )
        )
    for sname in sorted(set(c_sizes) & set(rs_sizes)):
        if c_sizes[sname] != rs_sizes[sname]:
            violations.append(
                Violation(
                    RULE_DSP_WIRE_MATCH,
                    WIRE_RS_REL,
                    f"struct '{sname}' size mismatch: C={c_sizes[sname]} Rust={rs_sizes[sname]}",
                )
            )

    for sname in sorted(set(c_structs) - set(rs_structs)):
        violations.append(
            Violation(
                RULE_DSP_WIRE_MATCH,
                WIRE_RS_REL,
                f"#[repr(C)] struct '{sname}' missing from Rust wire module",
            )
        )
    for sname in sorted(set(rs_structs) - set(c_structs)):
        violations.append(
            Violation(
                RULE_DSP_WIRE_MATCH,
                WIRE_H_REL,
                f"typedef struct '{sname}' missing from C wire header",
            )
        )
    for sname in sorted(set(c_structs) & set(rs_structs)):
        if c_structs[sname] != rs_structs[sname]:
            violations.append(
                Violation(
                    RULE_DSP_WIRE_MATCH,
                    WIRE_RS_REL,
                    f"struct '{sname}' field layout mismatch: C={c_structs[sname]} Rust={rs_structs[sname]}",
                )
            )


def _extract_comment_bodies(head_lines: list[str], ext: str) -> list[str]:
    bodies: list[str] = []
    in_block = False
    for line in head_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if ext in {".py", ".sh", ".txt"}:
            if stripped.startswith("#!"):
                continue
            if stripped.startswith("#"):
                bodies.append(stripped.lstrip("#").strip())
            continue
        if in_block:
            if "*/" in stripped:
                before = stripped.split("*/", 1)[0]
                bodies.append(before.lstrip("*").strip())
                in_block = False
            else:
                bodies.append(stripped.lstrip("*").strip())
            continue
        if stripped.startswith("//"):
            bodies.append(stripped[2:].strip())
        elif "/*" in stripped:
            after = stripped.split("/*", 1)[1]
            if "*/" in after:
                bodies.append(after.split("*/", 1)[0].lstrip("*").strip())
            else:
                bodies.append(after.lstrip("*").strip())
                in_block = True
    return bodies


def _has_descriptive_comment(head_lines: list[str], ext: str) -> bool:
    for body in _extract_comment_bodies(head_lines, ext):
        cleaned = _SPDX_RE.sub("", body)
        cleaned = re.sub(r"={2,}|-{2,}", "", cleaned).strip()
        alnum = sum(1 for ch in cleaned if ch.isalnum())
        if alnum >= 8:
            return True
    return False


def _check_provenance(
    root: Path,
    files: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None,
) -> None:
    dsp_files = [rel for rel in files if rel.startswith("dsp/")]
    if not dsp_files:
        return

    for rel in dsp_files:
        p = PurePosixPath(rel)
        if p.name in _DSP_EXEMPT_NAMES:
            continue
        ext = p.suffix.lower()
        is_code = ext in _DSP_CODE_EXTS
        is_allowlist = ext in _DSP_ALLOWLIST_EXTS
        if not (is_code or is_allowlist):
            continue

        text = _read(root, rel, cache)
        if text is None:
            continue
        lines = text.splitlines()
        head = lines[:20]
        head_text = "\n".join(head)

        if is_code and not _SPDX_RE.search(head_text):
            violations.append(
                Violation(
                    RULE_DSP_PROVENANCE,
                    rel,
                    "missing 'SPDX-License-Identifier:' in first 20 lines",
                )
            )
        if not _has_descriptive_comment(head, ext):
            violations.append(
                Violation(
                    RULE_DSP_PROVENANCE,
                    rel,
                    "missing descriptive provenance/purpose comment in first 20 lines",
                )
            )

        for idx, line in enumerate(lines, start=1):
            for label, pat in _PROPRIETARY_PATTERNS:
                if pat.search(line):
                    violations.append(
                        Violation(
                            RULE_DSP_PROVENANCE,
                            rel,
                            f"line {idx}: forbidden proprietary marker '{label}'",
                        )
                    )

        if rel == HMX_UTILS_REL:
            if not _HMX_PROVENANCE_RE.search(head_text):
                violations.append(
                    Violation(
                        RULE_DSP_PROVENANCE,
                        rel,
                        "hmx-utils.h must carry a clean-room or open-source provenance comment",
                    )
                )
            m_bad = _HMX_FORBIDDEN_PROVENANCE_RE.search(head_text)
            if m_bad is not None:
                violations.append(
                    Violation(
                        RULE_DSP_PROVENANCE,
                        rel,
                        f"hmx-utils.h claims forbidden provenance '{m_bad.group(0)}'",
                    )
                )


def check_dsp(
    root: Path,
    files: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None = None,
) -> None:
    _check_lib_name(root, files, violations, cache)
    _check_exports(root, files, violations, cache)
    _check_wire_match(root, violations, cache)
    _check_provenance(root, files, violations, cache)
