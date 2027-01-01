"""ABI and dynamic-linking rules: allowed-dlopen-only, c-abi, c-abi-types."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

from .repo import RustAnalysis, Violation, read_text_if_text

RULE_ALLOWED_DLOPEN_ONLY = "allowed-dlopen-only"
RULE_C_ABI = "c-abi"
RULE_C_ABI_TYPES = "c-abi-types"

RULES = (
    RULE_ALLOWED_DLOPEN_ONLY,
    RULE_C_ABI,
    RULE_C_ABI_TYPES,
)

SO_REF_RE = re.compile(r"([A-Za-z0-9._+-]+\.so(?:\.[0-9]+)*)(?![A-Za-z0-9_])")
ALLOWED_SO_EXACT = frozenset({"libvulkan.so", "libcdsprpc.so", "libsiren.so"})
ALLOWED_DSP_SO_RE = re.compile(r"^libsiren-htp-v[0-9a-z_]+\.so$")

HEADER_REL = "include/siren.h"
MAP_REL = "crates/siren-abi/siren.map"
ABI_SRC_DIR = "crates/siren-abi/src"
ABI_TYPES_REL = "crates/siren-abi/src/types.rs"

_C_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_C_ENUM_RE = re.compile(r"\btypedef\s+enum\s+(\w+)\s*\{([^}]*)\}\s*(\w+)\s*;")
_C_STRUCT_RE = re.compile(r"\btypedef\s+struct\s+(\w+)\s*\{([^}]*)\}\s*(\w+)\s*;")
_C_OPAQUE_STRUCT_RE = re.compile(r"\btypedef\s+struct\s+(\w+)\s+(\w+)\s*;")
_C_CB_RE = re.compile(r"\btypedef\s+([^;(]+?)\s*\(\s*\*\s*(\w+)\s*\)\s*\(([^)]*)\)\s*;")
_C_DEFINE_INT_RE = re.compile(r"^\s*#\s*define\s+(SIREN_[A-Z0-9_]+)\s+(-?(?:0x[0-9a-fA-F]+|\d+))\b", re.MULTILINE)
_C_FUNC_RE = re.compile(
    r"^(?!\s*(?:typedef|#|\}))\s*([A-Za-z_][\w\s\*]*?[\s\*])(siren_[a-z0-9_]+)\s*\(([^)]*)\)\s*;",
    re.MULTILINE,
)

_RUST_CONST_INT_RE = re.compile(
    r"\bpub\s+const\s+(SIREN_[A-Z0-9_]+)\s*:\s*i32\s*=\s*(-?(?:0x[0-9a-fA-F]+|\d+))\s*;"
)
_RUST_CB_RE = re.compile(
    r"\bpub\s+type\s+(Siren\w+Fn)\s*=\s*(?:unsafe\s+)?extern\s+\"C\"\s+fn\s*\(([^)]*)\)(?:\s*->\s*([^;]+))?\s*;"
)
_RUST_STRUCT_RE = re.compile(
    r"#\s*\[\s*repr\s*\(\s*C\s*\)\s*\](?:\s*#\[[^\]]*\])*\s*pub\s+struct\s+(\w+)\s*\{([^}]*)\}",
    re.DOTALL,
)
_RUST_OPAQUE_STRUCT_RE = re.compile(r"\bpub\s+struct\s+(Siren\w+)\s*\{")
_RUST_EXPORT_FN_RE = re.compile(
    r"#\s*\[\s*(?:unsafe\s*\(\s*no_mangle\s*\)|no_mangle)\s*\]"
    r"(?:\s*(?://[^\n]*|#\[[^\]]*\]))*"
    r"\s*pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+(siren_[a-z0-9_]+)\s*\(([^)]*)\)(?:\s*->\s*([^{]+?))?\s*\{",
    re.DOTALL,
)

_PRIMITIVE_C_TO_CANON = {
    "void": "void",
    "int8_t": "i8",
    "uint8_t": "u8",
    "int16_t": "i16",
    "uint16_t": "u16",
    "int32_t": "i32",
    "uint32_t": "u32",
    "int64_t": "i64",
    "uint64_t": "u64",
    "size_t": "usize",
    "float": "f32",
    "double": "f64",
    "char": "c_char",
}
_PRIMITIVE_RS_TO_CANON = {
    "()": "void",
    "i8": "i8",
    "u8": "u8",
    "i16": "i16",
    "u16": "u16",
    "i32": "i32",
    "u32": "u32",
    "i64": "i64",
    "u64": "u64",
    "usize": "usize",
    "f32": "f32",
    "f64": "f64",
    "c_char": "c_char",
    "c_void": "void",
    "c_int": "i32",
}
_CANON_SIZE_ALIGN_LP64: dict[str, tuple[int, int]] = {
    "i8": (1, 1),
    "u8": (1, 1),
    "c_char": (1, 1),
    "i16": (2, 2),
    "u16": (2, 2),
    "i32": (4, 4),
    "u32": (4, 4),
    "f32": (4, 4),
    "i64": (8, 8),
    "u64": (8, 8),
    "f64": (8, 8),
    "usize": (8, 8),
}


def check_allowed_dlopen_only(
    rel: str,
    analysis: RustAnalysis,
    violations: list[Violation],
) -> None:
    for str_line, lit in analysis.string_literals:
        if str_line in analysis.test_lines:
            continue
        for m_so in SO_REF_RE.finditer(lit):
            so_name = m_so.group(1)
            so_low = so_name.lower()
            if so_low in ALLOWED_SO_EXACT:
                continue
            if analysis.crate_name == "siren-hexagon" and ALLOWED_DSP_SO_RE.match(so_low):
                continue
            if analysis.crate_name == "siren-vulkan" and so_low == "libvulkan.so.1":
                continue
            violations.append(
                Violation(
                    RULE_ALLOWED_DLOPEN_ONLY,
                    rel,
                    f"line {str_line}: disallowed shared library reference '{so_name}'",
                )
            )


def _strip_c_comments(text: str) -> str:
    return _C_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _strip_rust_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.DOTALL)


def _snake_to_pascal(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_") if part)


def _canonical_c_type(raw: str, enum_names: set[str], cb_names: set[str]) -> str:
    s = re.sub(r"\s+", " ", raw.strip())
    if not s:
        return "void"
    ptr_depth = 0
    const_outer = False
    while s.endswith("*"):
        ptr_depth += 1
        s = s[:-1].strip()
    if s.startswith("const "):
        const_outer = True
        s = s[len("const ") :].strip()
    elif s.endswith(" const"):
        const_outer = True
        s = s[: -len(" const")].strip()

    # Handle double pointer such as `const char **`
    if ptr_depth == 2:
        inner_const = const_outer
        base = s
        if base in _PRIMITIVE_C_TO_CANON:
            base = _PRIMITIVE_C_TO_CANON[base]
        elif base.startswith("siren_"):
            base = _snake_to_pascal(base)
        inner = f"*{'const' if inner_const else 'mut'} {base}"
        return f"*mut {inner}"

    if ptr_depth == 1:
        base = s
        if base in _PRIMITIVE_C_TO_CANON:
            base = _PRIMITIVE_C_TO_CANON[base]
        elif base.startswith("siren_"):
            base = _snake_to_pascal(base)
        return f"*{'const' if const_outer else 'mut'} {base}"

    if s in enum_names:
        return "i32"
    if s in cb_names:
        return f"cb:{_snake_to_pascal(s)}"
    if s in _PRIMITIVE_C_TO_CANON:
        return _PRIMITIVE_C_TO_CANON[s]
    if s.startswith("siren_"):
        return _snake_to_pascal(s)
    return s


def _canonical_rs_type(raw: str | None, cb_names: set[str]) -> str:
    if raw is None:
        return "void"
    s = re.sub(r"\s+", " ", raw.strip())
    if not s or s == "()":
        return "void"
    opt_m = re.fullmatch(r"Option\s*<\s*(\w+)\s*>", s)
    if opt_m and opt_m.group(1) in cb_names:
        return f"cb:{opt_m.group(1)}"
    if s in cb_names:
        return f"cb:{s}"
    if s.startswith("*mut ") or s.startswith("*const "):
        qual, rest = s.split(" ", 1)
        return f"{qual} {_canonical_rs_type(rest, cb_names)}"
    return _PRIMITIVE_RS_TO_CANON.get(s, s)


def _lp64_size_align(canon_type: str) -> tuple[int, int] | None:
    if canon_type.startswith("*") or canon_type.startswith("cb:"):
        return (8, 8)
    return _CANON_SIZE_ALIGN_LP64.get(canon_type)


def _lp64_struct_layout(fields: list[tuple[str, str]]) -> tuple[int, list[tuple[str, int]]] | None:
    offset = 0
    max_align = 1
    offsets: list[tuple[str, int]] = []
    for name, ctype in fields:
        sa = _lp64_size_align(ctype)
        if sa is None:
            return None
        size, align = sa
        offset = (offset + align - 1) & ~(align - 1)
        offsets.append((name, offset))
        offset += size
        max_align = max(max_align, align)
    total = (offset + max_align - 1) & ~(max_align - 1)
    return total, offsets


def _parse_c_param_list(raw: str, enum_names: set[str], cb_names: set[str]) -> list[str]:
    stripped = raw.strip()
    if not stripped or stripped == "void":
        return []
    params: list[str] = []
    for part in stripped.split(","):
        p = re.sub(r"\s+", " ", part.strip())
        if not p:
            continue
        # Remove trailing parameter identifier while preserving pointer stars.
        m = re.match(r"^(.*[\s\*])([A-Za-z_]\w*)$", p)
        type_part = m.group(1) if m else p
        params.append(_canonical_c_type(type_part, enum_names, cb_names))
    return params


def _parse_rs_param_list(raw: str, cb_names: set[str]) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        return []
    params: list[str] = []
    for part in stripped.split(","):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            _, tpart = p.split(":", 1)
        else:
            tpart = p
        params.append(_canonical_rs_type(tpart, cb_names))
    return params


def _parse_c_header(text: str) -> dict[str, object]:
    clean = _strip_c_comments(text)
    enum_names: set[str] = set()
    constants: dict[str, int] = {}
    for m in _C_DEFINE_INT_RE.finditer(clean):
        constants[m.group(1)] = int(m.group(2), 0)
    for m in _C_ENUM_RE.finditer(clean):
        enum_names.add(m.group(1))
        enum_names.add(m.group(3))
        body = m.group(2)
        next_val = 0
        for item in body.split(","):
            entry = item.strip()
            if not entry:
                continue
            if "=" in entry:
                name, val_s = entry.split("=", 1)
                name = name.strip()
                val = int(val_s.strip(), 0)
            else:
                name = entry
                val = next_val
            constants[name] = val
            next_val = val + 1

    callbacks: dict[str, tuple[str, list[str]]] = {}
    cb_names_raw: set[str] = set()
    for m in _C_CB_RE.finditer(clean):
        cb_names_raw.add(m.group(2))
    for m in _C_CB_RE.finditer(clean):
        ret = _canonical_c_type(m.group(1), enum_names, cb_names_raw)
        name = _snake_to_pascal(m.group(2))
        params = _parse_c_param_list(m.group(3), enum_names, cb_names_raw)
        callbacks[name] = (ret, params)

    opaque_structs: set[str] = set()
    for m in _C_OPAQUE_STRUCT_RE.finditer(clean):
        opaque_structs.add(_snake_to_pascal(m.group(2)))

    structs: dict[str, list[tuple[str, str]]] = {}
    for m in _C_STRUCT_RE.finditer(clean):
        sname = _snake_to_pascal(m.group(3))
        fields: list[tuple[str, str]] = []
        for stmt in m.group(2).split(";"):
            s = re.sub(r"\s+", " ", stmt.strip())
            if not s:
                continue
            fm = re.match(r"^(.*[\s\*])([A-Za-z_]\w*)$", s)
            if fm is None:
                continue
            ftype = _canonical_c_type(fm.group(1), enum_names, cb_names_raw)
            fname = fm.group(2)
            fields.append((fname, ftype))
        structs[sname] = fields

    funcs: dict[str, tuple[str, list[str]]] = {}
    for m in _C_FUNC_RE.finditer(clean):
        ret = _canonical_c_type(m.group(1), enum_names, cb_names_raw)
        fname = m.group(2)
        params = _parse_c_param_list(m.group(3), enum_names, cb_names_raw)
        funcs[fname] = (ret, params)

    return {
        "constants": constants,
        "callbacks": callbacks,
        "opaque_structs": opaque_structs,
        "structs": structs,
        "funcs": funcs,
    }


def _parse_rust_types(text: str) -> dict[str, object]:
    clean = _strip_rust_comments(text)
    constants: dict[str, int] = {}
    for m in _RUST_CONST_INT_RE.finditer(clean):
        constants[m.group(1)] = int(m.group(2), 0)

    cb_names = {m.group(1) for m in _RUST_CB_RE.finditer(clean)}
    callbacks: dict[str, tuple[str, list[str]]] = {}
    for m in _RUST_CB_RE.finditer(clean):
        name = m.group(1)
        params = _parse_rs_param_list(m.group(2), cb_names)
        ret = _canonical_rs_type(m.group(3), cb_names)
        callbacks[name] = (ret, params)

    structs: dict[str, list[tuple[str, str]]] = {}
    for m in _RUST_STRUCT_RE.finditer(clean):
        sname = m.group(1)
        fields: list[tuple[str, str]] = []
        for line in m.group(2).split(","):
            s = re.sub(r"\s+", " ", line.strip())
            if not s:
                continue
            fm = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:r#)?([A-Za-z_]\w*)\s*:\s*(.+)$", s)
            if fm is None:
                continue
            fname = fm.group(1)
            ftype = _canonical_rs_type(fm.group(2), cb_names)
            fields.append((fname, ftype))
        structs[sname] = fields

    all_structs = {m.group(1) for m in _RUST_OPAQUE_STRUCT_RE.finditer(clean)}
    return {
        "constants": constants,
        "callbacks": callbacks,
        "structs": structs,
        "all_structs": all_structs,
    }


def _parse_rust_exports(root: Path, cb_names: set[str]) -> dict[str, tuple[str, list[str]]]:
    exports: dict[str, tuple[str, list[str]]] = {}
    src_dir = root / ABI_SRC_DIR
    if not src_dir.is_dir():
        return exports
    for path in sorted(src_dir.rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(f"{ABI_SRC_DIR}/bin/"):
            continue
        text = read_text_if_text(path)
        if text is None:
            continue
        clean = _strip_rust_comments(text)
        for m in _RUST_EXPORT_FN_RE.finditer(clean):
            fname = m.group(1)
            params = _parse_rs_param_list(m.group(2), cb_names)
            ret = _canonical_rs_type(m.group(3), cb_names)
            exports[fname] = (ret, params)
    return exports


def _parse_version_script(text: str) -> tuple[list[str], bool]:
    clean = _strip_c_comments(text)
    globals_list: list[str] = []
    has_local_star = False
    section: str | None = None
    for raw in clean.splitlines():
        line = raw.strip()
        if not line or line in ("{", "};"):
            continue
        if re.match(r"^global\s*:", line):
            section = "global"
            rest = line.split(":", 1)[1]
        elif re.match(r"^local\s*:", line):
            section = "local"
            rest = line.split(":", 1)[1]
        else:
            rest = line
        for item in rest.split(";"):
            tok = item.strip()
            if not tok:
                continue
            if section == "global":
                globals_list.append(tok)
            elif section == "local" and tok == "*":
                has_local_star = True
    return globals_list, has_local_star


def check_c_abi(root: Path, violations: list[Violation]) -> None:
    header_path = root / HEADER_REL
    types_path = root / ABI_TYPES_REL
    map_path = root / MAP_REL
    if not header_path.is_file() or not types_path.is_file():
        return

    header_text = read_text_if_text(header_path)
    types_text = read_text_if_text(types_path)
    if header_text is None or types_text is None:
        return

    c = _parse_c_header(header_text)
    rs = _parse_rust_types(types_text)

    # ---- Rule: c-abi-types ----
    c_consts: dict[str, int] = c["constants"]  # type: ignore[assignment]
    rs_consts: dict[str, int] = rs["constants"]  # type: ignore[assignment]
    for name in sorted(set(c_consts) - set(rs_consts)):
        violations.append(
            Violation(RULE_C_ABI_TYPES, ABI_TYPES_REL, f"constant/enum '{name}' missing from Rust (C={c_consts[name]})")
        )
    for name in sorted(set(rs_consts) - set(c_consts)):
        violations.append(
            Violation(RULE_C_ABI_TYPES, HEADER_REL, f"constant/enum '{name}' missing from header (Rust={rs_consts[name]})")
        )
    for name in sorted(set(c_consts) & set(rs_consts)):
        if c_consts[name] != rs_consts[name]:
            violations.append(
                Violation(
                    RULE_C_ABI_TYPES,
                    ABI_TYPES_REL,
                    f"enum/constant '{name}' value mismatch: C={c_consts[name]} Rust={rs_consts[name]}",
                )
            )

    c_cbs: dict[str, tuple[str, list[str]]] = c["callbacks"]  # type: ignore[assignment]
    rs_cbs: dict[str, tuple[str, list[str]]] = rs["callbacks"]  # type: ignore[assignment]
    for name in sorted(set(c_cbs) - set(rs_cbs)):
        violations.append(Violation(RULE_C_ABI_TYPES, ABI_TYPES_REL, f"callback type '{name}' missing from Rust"))
    for name in sorted(set(rs_cbs) - set(c_cbs)):
        violations.append(Violation(RULE_C_ABI_TYPES, HEADER_REL, f"callback type '{name}' missing from header"))
    for name in sorted(set(c_cbs) & set(rs_cbs)):
        if c_cbs[name] != rs_cbs[name]:
            violations.append(
                Violation(
                    RULE_C_ABI_TYPES,
                    ABI_TYPES_REL,
                    f"callback '{name}' mismatch: C={c_cbs[name]} Rust={rs_cbs[name]}",
                )
            )

    c_opaque: set[str] = c["opaque_structs"]  # type: ignore[assignment]
    rs_all_structs: set[str] = rs["all_structs"]  # type: ignore[assignment]
    for name in sorted(c_opaque - rs_all_structs):
        violations.append(Violation(RULE_C_ABI_TYPES, ABI_TYPES_REL, f"opaque struct '{name}' missing from Rust"))

    c_structs: dict[str, list[tuple[str, str]]] = c["structs"]  # type: ignore[assignment]
    rs_structs: dict[str, list[tuple[str, str]]] = rs["structs"]  # type: ignore[assignment]
    for name in sorted(set(c_structs) - set(rs_structs)):
        violations.append(Violation(RULE_C_ABI_TYPES, ABI_TYPES_REL, f"struct '{name}' missing from Rust"))
    for name in sorted(set(rs_structs) - set(c_structs)):
        violations.append(Violation(RULE_C_ABI_TYPES, HEADER_REL, f"struct '{name}' missing from header"))
    for name in sorted(set(c_structs) & set(rs_structs)):
        cf = c_structs[name]
        rf = rs_structs[name]
        if cf != rf:
            violations.append(
                Violation(
                    RULE_C_ABI_TYPES,
                    ABI_TYPES_REL,
                    f"struct '{name}' fields mismatch: C={cf} Rust={rf}",
                )
            )
            continue
        cl = _lp64_struct_layout(cf)
        rl = _lp64_struct_layout(rf)
        if cl != rl:
            violations.append(
                Violation(
                    RULE_C_ABI_TYPES,
                    ABI_TYPES_REL,
                    f"struct '{name}' LP64 layout mismatch: C={cl} Rust={rl}",
                )
            )

    # ---- Rule: c-abi ----
    c_funcs: dict[str, tuple[str, list[str]]] = c["funcs"]  # type: ignore[assignment]
    rs_funcs = _parse_rust_exports(root, set(rs_cbs))
    for fname in sorted(set(c_funcs) - set(rs_funcs)):
        violations.append(Violation(RULE_C_ABI, ABI_SRC_DIR, f"exported function '{fname}' missing from siren-abi"))
    for fname in sorted(set(rs_funcs) - set(c_funcs)):
        violations.append(Violation(RULE_C_ABI, HEADER_REL, f"exported function '{fname}' missing from include/siren.h"))
    for fname in sorted(set(c_funcs) & set(rs_funcs)):
        c_ret, c_params = c_funcs[fname]
        r_ret, r_params = rs_funcs[fname]
        if c_ret != r_ret:
            violations.append(
                Violation(RULE_C_ABI, ABI_SRC_DIR, f"function '{fname}' return type mismatch: C='{c_ret}' Rust='{r_ret}'")
            )
        if c_params != r_params:
            violations.append(
                Violation(
                    RULE_C_ABI,
                    ABI_SRC_DIR,
                    f"function '{fname}' parameter mismatch: C={c_params} Rust={r_params}",
                )
            )

    if not map_path.is_file():
        violations.append(Violation(RULE_C_ABI, MAP_REL, "missing linker version script"))
        return
    map_text = read_text_if_text(map_path)
    if map_text is None:
        violations.append(Violation(RULE_C_ABI, MAP_REL, "siren.map is not valid text"))
        return
    globals_list, has_local_star = _parse_version_script(map_text)
    if not has_local_star:
        violations.append(Violation(RULE_C_ABI, MAP_REL, "missing 'local: *;' rule to hide internal symbols"))
    for fname in sorted(set(c_funcs) | set(rs_funcs)):
        if not any(fnmatch.fnmatchcase(fname, pat) for pat in globals_list):
            violations.append(
                Violation(RULE_C_ABI, MAP_REL, f"exported function '{fname}' is not matched by global: exports")
            )

    # Verify the real C compile-time layout test covers every non-opaque struct and field.
    abi_tests_path = root / "crates/siren-abi/tests/abi_tests.rs"
    if abi_tests_path.is_file():
        abi_tests_text = read_text_if_text(abi_tests_path) or ""
        for m in _C_STRUCT_RE.finditer(_strip_c_comments(header_text)):
            c_sname = m.group(3)
            if f"CHECK_SIZE({c_sname}," not in abi_tests_text:
                violations.append(
                    Violation(
                        RULE_C_ABI_TYPES,
                        "crates/siren-abi/tests/abi_tests.rs",
                        f"missing CHECK_SIZE({c_sname}, ...) in C layout compile check",
                    )
                )
            for fname, _ftype in c_structs.get(_snake_to_pascal(c_sname), []):
                if f"CHECK_OFF({c_sname}, {fname}," not in abi_tests_text:
                    violations.append(
                        Violation(
                            RULE_C_ABI_TYPES,
                            "crates/siren-abi/tests/abi_tests.rs",
                            f"missing CHECK_OFF({c_sname}, {fname}, ...) in C layout compile check",
                        )
                    )
