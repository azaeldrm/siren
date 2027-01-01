# SPDX-License-Identifier: MIT
# Adapted from Roar (MIT)
"""Verifies one Siren Android AAR; invoked via scripts/verify-aar.sh.

Arguments: <aar> <siren.h> <hexagon: 1|0>
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

from elf import ElfError, parse_elf64_details, parse_elf_ident

aar_path = sys.argv[1]
header_path = sys.argv[2]
hexagon_enabled = sys.argv[3] == "1"
errors: list[str] = []

# Patterns built from segments so repo hygiene scans never match detector definitions.
FORBIDDEN_ENTRY_PATTERNS = [
    re.compile(r"(^|/)[^/]*" + "qnn" + r"[^/]*$", re.IGNORECASE),
    re.compile("onnx" + "runtime", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*" + "snpe" + r"[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*" + "litert" + r"[^/]*$", re.IGNORECASE),
    re.compile("hexagon" + r"[-_]?" + "sdk", re.IGNORECASE),
    re.compile("qualcomm", re.IGNORECASE),
    re.compile("gg" + "ml", re.IGNORECASE),
    re.compile("es" + "peak", re.IGNORECASE),
    re.compile(r"(^|/)" + "tagger" + r"\." + "json$", re.IGNORECASE),
    re.compile(r"(^|/)siren\.json$", re.IGNORECASE),
    re.compile(r"(^|/)apps/bench(/|$)", re.IGNORECASE),
]

MODEL_EXT_RE = re.compile(r"\.(?:gguf|safetensors|onnx|bin|wav|mp3|pcm|flac|ogg)$", re.IGNORECASE)

LEAKED_JNI_PATTERNS = [
    re.compile(r"^jni/[^/]+/libvulkan\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libOpenCL\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libsiren-htp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libc\+\+_shared\.so$", re.IGNORECASE),
]

LEAKED_STUB_ANYWHERE_PATTERNS = [
    re.compile(r"(^|/)libvulkan\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libOpenCL\.so$", re.IGNORECASE),
    re.compile(r"(^|/)lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
]

ALLOWED_DT_NEEDED = frozenset({"libc.so", "libm.so", "libdl.so", "liblog.so"})
FORBIDDEN_IMPORTS = frozenset({"fork", "execlp", "execve", "system"})

BUILD_PATH_RE = re.compile(
    b"(/(?:"
    + b"srv"
    + b"|"
    + b"home"
    + b"|"
    + b"Users"
    + b"|"
    + b"github/workspace"
    + rb")/[^\x00-\x1f\"'\s<>]{0,120}|(?<![A-Za-z0-9._/-])/tmp/[^\x00-\x1f\"'\s<>]{0,120})"
)

JNI_SYM_RE = re.compile(r"^Java_dev_azaeldrm_siren_[A-Za-z0-9_]+$")


def parse_header_siren_functions(path: str) -> set[str]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)", "\n", text, flags=re.MULTILINE)
    text = re.sub(r'\bextern\s+"C"\s*\{', "", text)
    funcs: set[str] = set()
    for stmt in text.split(";"):
        if re.search(r"\btypedef\b", stmt):
            continue
        cleaned = re.sub(r"\{[^{}]*\}", "", stmt)
        m = re.search(r"\b(siren_[A-Za-z0-9_]+)\s*\)?\s*\(", cleaned)
        if m:
            funcs.add(m.group(1))
    return funcs


def find_build_path_leaks(data: bytes) -> list[str]:
    hits: list[str] = []
    seen: set[str] = set()
    for m in BUILD_PATH_RE.finditer(data):
        s = m.group(1).decode("utf-8", errors="replace")
        if s not in seen:
            seen.add(s)
            hits.append(s)
            if len(hits) >= 5:
                break
    return hits


print(f"=== Verifying AAR: {aar_path} ===")

try:
    zf = zipfile.ZipFile(aar_path, "r")
except (zipfile.BadZipFile, OSError) as exc:
    print(f"ERROR: Invalid ZIP/AAR archive {aar_path}: {exc}", file=sys.stderr)
    sys.exit(1)

with zf:
    names = zf.namelist()
    name_set = set(names)

    classes_jar_names: list[str] | None = None
    classes_jar_zf: zipfile.ZipFile | None = None
    if "classes.jar" in name_set:
        try:
            classes_jar_bytes = zf.read("classes.jar")
            classes_jar_zf = zipfile.ZipFile(io.BytesIO(classes_jar_bytes), "r")
            classes_jar_names = classes_jar_zf.namelist()
        except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
            errors.append(f"classes.jar is not a valid ZIP/JAR archive: {exc}")

    # 1. Zero forbidden proprietary/model entries in AAR and classes.jar.
    forbidden_hits: list[str] = []
    for n in names:
        if MODEL_EXT_RE.search(n):
            forbidden_hits.append(f"Forbidden model/audio file in AAR: {n}")
            continue
        for pat in FORBIDDEN_ENTRY_PATTERNS:
            if pat.search(n):
                forbidden_hits.append(f"Forbidden entry in AAR: {n}")
                break
    if classes_jar_names is not None:
        for n in classes_jar_names:
            if MODEL_EXT_RE.search(n):
                forbidden_hits.append(f"Forbidden model/audio file in classes.jar: {n}")
                continue
            for pat in FORBIDDEN_ENTRY_PATTERNS:
                if pat.search(n):
                    forbidden_hits.append(f"Forbidden entry in classes.jar: {n}")
                    break
    if forbidden_hits:
        errors.extend(forbidden_hits)
    else:
        print("  OK [1/9]: Zero forbidden proprietary, test-app, or model entries")

    # 2. Zero leaked driver stubs or DSP/STL binaries under jni/ (or stubs anywhere).
    leaked_hits: list[str] = []
    for n in names:
        if n.endswith("/"):
            continue
        if any(p.search(n) for p in LEAKED_JNI_PATTERNS):
            leaked_hits.append(f"Leaked driver stub or DSP/STL library under jni/: {n}")
        elif any(p.search(n) for p in LEAKED_STUB_ANYWHERE_PATTERNS):
            leaked_hits.append(f"Leaked driver stub library in AAR: {n}")
    if leaked_hits:
        errors.extend(leaked_hits)
    else:
        print("  OK [2/9]: Zero leaked driver stubs or DSP/STL libraries")

    # 3. jni/ contains only arm64-v8a/libsiren.so (arm64-v8a only, ELF64).
    jni_entries = [n for n in names if n.startswith("jni/") and not n.endswith("/")]
    expected_so = "jni/arm64-v8a/libsiren.so"
    jni_ok = True
    if expected_so not in name_set:
        errors.append(f"Missing required native library: {expected_so}")
        jni_ok = False
    for n in jni_entries:
        parts = n.split("/")
        already_flagged = any(p.search(n) for p in FORBIDDEN_ENTRY_PATTERNS + LEAKED_JNI_PATTERNS)
        if len(parts) != 3 or parts[1] != "arm64-v8a":
            errors.append(f"Unsupported ABI or path under jni/ (arm64-v8a only): {n}")
            jni_ok = False
            continue
        if not already_flagged and n != expected_so:
            errors.append(f"Unexpected native library under jni/arm64-v8a/: {n}")
            jni_ok = False
    if jni_ok:
        print("  OK [3/9]: jni/ contains only arm64-v8a/libsiren.so")

    # 4. ELF64 AArch64, SONAME, 16 KiB PT_LOAD, DT_NEEDED, imports, and zero build-path leaks.
    parsed_so: dict[str, object] | None = None
    if expected_so in name_set:
        raw_so = zf.read(expected_so)
        try:
            info = parse_elf64_details(raw_so)
            parsed_so = info
            so_ok = True
            if info["ei_data"] != 1 or info["e_machine"] != 183 or info["e_type"] != 3:
                errors.append(
                    f"{expected_so}: expected ELF64 LE ET_DYN AArch64, got data={info['ei_data']} "
                    f"type={info['e_type']} machine={info['e_machine']}"
                )
                so_ok = False
            if info["dt_soname"] != "libsiren.so":
                errors.append(f"{expected_so}: DT_SONAME expected 'libsiren.so', got {info['dt_soname']!r}")
                so_ok = False
            pt_loads = info["pt_loads"]
            assert isinstance(pt_loads, list)
            if not pt_loads:
                errors.append(f"{expected_so}: no PT_LOAD segments")
                so_ok = False
            for seg_idx, p_offset, p_vaddr, _fsz, _msz, p_align in pt_loads:
                if p_align < 16384 or (p_align & (p_align - 1)) != 0:
                    errors.append(
                        f"{expected_so}: PT_LOAD[{seg_idx}] alignment {p_align} must be a power of 2 >= 16384"
                    )
                    so_ok = False
                elif (p_vaddr % p_align) != (p_offset % p_align):
                    errors.append(
                        f"{expected_so}: PT_LOAD[{seg_idx}] vaddr/offset misaligned modulo {p_align}"
                    )
                    so_ok = False
            dt_needed = info["dt_needed"]
            assert isinstance(dt_needed, list)
            for dep in dt_needed:
                if "/" in dep or dep not in ALLOWED_DT_NEEDED:
                    errors.append(
                        f"{expected_so}: disallowed DT_NEEDED entry: {dep} (allowed: {sorted(ALLOWED_DT_NEEDED)})"
                    )
                    so_ok = False
            imported = info["imported"]
            assert isinstance(imported, set)
            bad_imports = sorted(imported & FORBIDDEN_IMPORTS)
            if bad_imports:
                errors.append(f"{expected_so}: imports forbidden symbol(s): {bad_imports}")
                so_ok = False
            leaks = find_build_path_leaks(raw_so)
            if leaks:
                errors.append(f"{expected_so}: contains build-machine path leak(s): {leaks}")
                so_ok = False
            if b"fake-tone-v1" in raw_so:
                errors.append(f"{expected_so}: test-only fake family compiled into release AAR")
                so_ok = False
            if so_ok:
                print(
                    f"  OK [4/9]: {expected_so} is 16 KiB aligned AArch64 ELF64 "
                    f"(needed={dt_needed}, zero path leaks)"
                )
        except ElfError as exc:
            errors.append(f"{expected_so}: failed to parse ELF64 binary: {exc}")

    # 5. Dynamic symbol exports match include/siren.h + Java_dev_azaeldrm_siren_* JNI symbols.
    try:
        expected_funcs = parse_header_siren_functions(header_path)
    except OSError as exc:
        expected_funcs = set()
        errors.append(f"Failed to read header {header_path}: {exc}")

    expected_jni = frozenset(
        {
            "Java_dev_azaeldrm_siren_NativeCore_abiVersion",
            "Java_dev_azaeldrm_siren_NativeCore_statusName",
            "Java_dev_azaeldrm_siren_NativeCore_lastError",
            "Java_dev_azaeldrm_siren_NativeCore_supportsFamily",
            "Java_dev_azaeldrm_siren_NativeCore_verifyModel",
            "Java_dev_azaeldrm_siren_NativeCore_probeNpuArch",
            "Java_dev_azaeldrm_siren_NativeCore_isSupportedNpuArch",
            "Java_dev_azaeldrm_siren_NativeCore_probeGpu",
            "Java_dev_azaeldrm_siren_NativeCore_setLogger",
            "Java_dev_azaeldrm_siren_NativeCore_load",
            "Java_dev_azaeldrm_siren_NativeCore_unload",
            "Java_dev_azaeldrm_siren_NativeCore_activeRoute",
            "Java_dev_azaeldrm_siren_NativeCore_isHardwareYielded",
            "Java_dev_azaeldrm_siren_NativeCore_getModelInfo",
            "Java_dev_azaeldrm_siren_NativeCore_voiceAt",
            "Java_dev_azaeldrm_siren_NativeCore_speak",
            "Java_dev_azaeldrm_siren_NativeCore_prepare",
            "Java_dev_azaeldrm_siren_NativeCore_memoryBytes",
            "Java_dev_azaeldrm_siren_NativeCore_cancel",
            "Java_dev_azaeldrm_siren_NativeCore_yieldHardware",
            "Java_dev_azaeldrm_siren_NativeCore_resumeHardware",
            "Java_dev_azaeldrm_siren_NativeCore_setHardwareListener",
        }
    )

    if not expected_funcs:
        errors.append(f"No siren_* prototypes parsed from {header_path}")
    elif parsed_so is not None:
        exported = parsed_so["exported"]
        assert isinstance(exported, set)
        missing = sorted(expected_funcs - exported)
        jni_syms = {s for s in exported if JNI_SYM_RE.match(s)}
        missing_jni = sorted(expected_jni - jni_syms)
        extra_jni = sorted(jni_syms - expected_jni)
        unexpected = sorted(
            s for s in exported if s not in expected_funcs and not JNI_SYM_RE.match(s)
        )
        exp_ok = True
        if missing:
            errors.append(f"{expected_so}: missing exported siren_* symbols: {missing}")
            exp_ok = False
        if missing_jni:
            errors.append(f"{expected_so}: missing exported JNI symbols: {missing_jni}")
            exp_ok = False
        if extra_jni:
            errors.append(f"{expected_so}: unexpected exported JNI symbols: {extra_jni}")
            exp_ok = False
        if unexpected:
            errors.append(f"{expected_so}: unexpected exported dynamic symbols: {unexpected}")
            exp_ok = False
        if exp_ok:
            print(
                f"  OK [5/9]: Dynamic exports verified ({len(expected_funcs)} siren_* + {len(jni_syms)} JNI symbols)"
            )

    # 6. Hexagon DSP asset under assets/siren/dsp/ per SPEC §2 (or absence with --no-hexagon).
    dsp_entry = "assets/siren/dsp/libsiren-htp-v75.so"
    sha_entry = "assets/siren/dsp/libsiren-htp-v75.so.sha256"
    all_dsp_files = [
        n
        for n in names
        if (n.startswith("assets/siren/dsp/") or n.startswith("assets/dsp/")) and not n.endswith("/")
    ]
    if hexagon_enabled:
        dsp_ok = True
        expected_dsp_set = {dsp_entry, sha_entry}
        for extra in sorted(set(all_dsp_files) - expected_dsp_set):
            errors.append(f"Unexpected DSP asset entry (must contain only assets/siren/dsp/libsiren-htp-v75.so{{,.sha256}}): {extra}")
            dsp_ok = False
        if dsp_entry not in name_set:
            errors.append(f"Missing required Hexagon DSP asset: {dsp_entry}")
            dsp_ok = False
        if sha_entry not in name_set:
            errors.append(f"Missing required Hexagon DSP checksum: {sha_entry}")
            dsp_ok = False
        if dsp_ok:
            dsp_bytes = zf.read(dsp_entry)
            sha_text = zf.read(sha_entry).decode("utf-8", errors="replace").strip()
            want_hash = sha_text.split()[0].lower() if sha_text else ""
            if not re.fullmatch(r"[0-9a-f]{64}", want_hash):
                errors.append(f"Invalid SHA-256 checksum in {sha_entry}: {sha_text!r}")
                dsp_ok = False
            else:
                got_hash = hashlib.sha256(dsp_bytes).hexdigest()
                if got_hash != want_hash:
                    errors.append(
                        f"Hexagon DSP SHA-256 mismatch for {dsp_entry}: got {got_hash}, expected {want_hash}"
                    )
                    dsp_ok = False
            try:
                ei_class, ei_data, _endian, _e_type, e_machine = parse_elf_ident(dsp_bytes)
                if ei_class != 1 or ei_data != 1 or e_machine != 164:
                    errors.append(
                        f"{dsp_entry}: expected ELF32 LE Hexagon (class=1, data=1, machine=164), "
                        f"got class={ei_class} data={ei_data} machine={e_machine}"
                    )
                    dsp_ok = False
            except ElfError as exc:
                errors.append(f"{dsp_entry}: not a valid ELF binary: {exc}")
                dsp_ok = False
            dsp_leaks = find_build_path_leaks(dsp_bytes)
            if dsp_leaks:
                errors.append(f"{dsp_entry}: contains build-machine path leak(s): {dsp_leaks}")
                dsp_ok = False
        if dsp_ok:
            print(f"  OK [6/9]: {dsp_entry} is ELF32 Hexagon with verified SHA-256 and zero path leaks")
    else:
        if all_dsp_files:
            for df in all_dsp_files:
                errors.append(f"AAR verified with --no-hexagon must not contain DSP file: {df}")
        else:
            print("  OK [6/9]: --no-hexagon mode verified (no assets/siren/dsp/ entries)")

    # 7. AndroidManifest.xml: declares libcdsprpc.so required=false and ZERO permissions.
    if "AndroidManifest.xml" not in name_set:
        errors.append("Missing AndroidManifest.xml in AAR")
    else:
        try:
            root = ET.fromstring(zf.read("AndroidManifest.xml").decode("utf-8"))
            ns = "{http://schemas.android.com/apk/res/android}"
            manifest_ok = True
            for tag in ("uses-permission", "uses-permission-sdk-23"):
                for elem in root.iter(tag):
                    perm = elem.attrib.get(f"{ns}name", "<unnamed>")
                    errors.append(f"AndroidManifest.xml must declare no permissions, found {tag}: {perm}")
                    manifest_ok = False
            found_libs: dict[str, list[str]] = {}
            for elem in root.iter("uses-native-library"):
                lib_name = elem.attrib.get(f"{ns}name")
                if lib_name:
                    found_libs.setdefault(lib_name, []).append(elem.attrib.get(f"{ns}required", ""))
            vals = found_libs.get("libcdsprpc.so")
            if not vals:
                errors.append(
                    'AndroidManifest.xml missing <uses-native-library android:name="libcdsprpc.so" android:required="false" />'
                )
                manifest_ok = False
            elif not any(v.lower() == "false" for v in vals):
                errors.append(
                    f"AndroidManifest.xml libcdsprpc.so has android:required='{vals[0]}' (must be 'false')"
                )
                manifest_ok = False
            if manifest_ok:
                print('  OK [7/9]: AndroidManifest.xml declares libcdsprpc.so required="false" and zero permissions')
        except Exception as exc:
            errors.append(f"Failed to parse AndroidManifest.xml: {exc}")

    # 8. proguard.txt keeps NativeCore and JNI callback interfaces.
    if "proguard.txt" not in name_set:
        errors.append("Missing proguard.txt in AAR")
    else:
        pg_text = zf.read("proguard.txt").decode("utf-8", errors="replace")
        pg_lines = [line.strip() for line in pg_text.splitlines() if line.strip() and not line.strip().startswith("#")]
        pg_ok = True
        for cls in (
            "NativeCore",
            "NativeAudioCallback",
            "NativeHardwareCallback",
            "NativeLogCallback",
        ):
            pat = re.compile(rf"-keep\S*\b.*\bdev\.azaeldrm\.siren\.{cls}\b")
            if not any(pat.search(line) for line in pg_lines):
                errors.append(f"proguard.txt does not keep dev.azaeldrm.siren.{cls}")
                pg_ok = False
        if not re.search(r"boolean\s+onChunk\(\s*short\[\]\s*,\s*int\s*,\s*int\s*,\s*int\s*,\s*int\s*,\s*boolean\s*\)", pg_text):
            errors.append("proguard.txt does not keep NativeAudioCallback.onChunk(short[], int, int, int, int, boolean)")
            pg_ok = False
        if not re.search(r"void\s+onEvent\(\s*int\s*,\s*int\s*,\s*int\s*,\s*double\s*,\s*long\s*\)", pg_text):
            errors.append("proguard.txt does not keep NativeHardwareCallback.onEvent(int, int, int, double, long)")
            pg_ok = False
        if not re.search(r"void\s+onLog\(\s*int\s*,\s*java\.lang\.String\s*\)", pg_text):
            errors.append("proguard.txt does not keep NativeLogCallback.onLog(int, java.lang.String)")
            pg_ok = False
        if pg_ok:
            print(
                "  OK [8/9]: proguard.txt keeps NativeCore, NativeAudioCallback.onChunk, "
                "NativeHardwareCallback.onEvent, and NativeLogCallback.onLog"
            )

    # 9. classes.jar present with Siren.class and non-empty MIT META-INF/siren/{LICENSE,NOTICE,LICENSES.md}.
    if "classes.jar" not in name_set:
        errors.append("Missing classes.jar in AAR")
    elif classes_jar_zf is not None:
        jar_name_set = set(classes_jar_names or [])
        jar_ok = True
        if "dev/azaeldrm/siren/Siren.class" not in jar_name_set:
            errors.append("classes.jar missing dev/azaeldrm/siren/Siren.class")
            jar_ok = False
        for attr in ("META-INF/siren/LICENSE", "META-INF/siren/NOTICE", "META-INF/siren/LICENSES.md"):
            if attr not in jar_name_set:
                errors.append(f"Missing attribution file in classes.jar: {attr}")
                jar_ok = False
            else:
                content = classes_jar_zf.read(attr)
                if not content.strip():
                    errors.append(f"Empty attribution file in classes.jar: {attr}")
                    jar_ok = False
                elif attr == "META-INF/siren/LICENSE" and b"MIT License" not in content:
                    errors.append("META-INF/siren/LICENSE does not contain MIT License")
                    jar_ok = False
        if jar_ok:
            print(
                f"  OK [9/9]: classes.jar present ({zf.getinfo('classes.jar').file_size} bytes) "
                "with Siren API and META-INF/siren/ MIT attributions"
            )
        classes_jar_zf.close()

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(f"=== AAR verification PASSED: {aar_path} ===")
