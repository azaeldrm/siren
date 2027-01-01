# SPDX-License-Identifier: MIT
# Adapted from Roar (MIT)
"""Tampers with copies of a verified AAR and asserts verify-aar.sh catches each violation.

Invoked via scripts/verify-aar.sh --self-test.
Arguments: <aar> <siren.h> <hexagon: 1|0> <temp_dir> <verify-aar.sh>
"""

from __future__ import annotations

import io
import os
import re
import struct
import subprocess
import sys
import zipfile

src_aar = sys.argv[1]
header_path = sys.argv[2]
hexagon_enabled = sys.argv[3] == "1"
tmp_dir = sys.argv[4]
self_script = sys.argv[5]


def write_aar(name: str, entries: dict[str, bytes]) -> str:
    dst = os.path.join(tmp_dir, f"{name}.aar")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in entries.items():
            zout.writestr(k, v)
    return dst


def modify_jar(jar_bytes: bytes, transform) -> bytes:
    with zipfile.ZipFile(io.BytesIO(jar_bytes), "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    transform(items)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in items.items():
            zout.writestr(k, v)
    return buf.getvalue()


def patch_first_pt_load_align(elf: bytes, new_align: int) -> bytes:
    b = bytearray(elf)
    endian = "<" if b[5] == 1 else ">"
    e_phoff = struct.unpack_from(endian + "Q", b, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(endian + "HH", b, 54)
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if struct.unpack_from(endian + "I", b, off)[0] == 1:
            struct.pack_into(endian + "Q", b, off + 48, new_align)
            return bytes(b)
    raise RuntimeError("No PT_LOAD segment found")


def patch_dynstr_bytes(elf: bytes, old: bytes, new: bytes) -> bytes:
    assert len(old) == len(new)
    idx = elf.find(old)
    if idx == -1:
        raise RuntimeError(f"Could not find {old!r} in ELF")
    return elf[:idx] + new + elf[idx + len(old) :]


with zipfile.ZipFile(src_aar, "r") as zin:
    base_entries = {info.filename: zin.read(info.filename) for info in zin.infolist()}

cases: list[tuple[str, object, str]] = []


def add_case(name: str, transform, expected_regex: str) -> None:
    cases.append((name, transform, expected_regex))


# 1. Forbidden vendor library entry
qnn_name = "jni/arm64-v8a/lib" + "Qnn" + "Htp.so"
add_case(
    "forbidden_vendor",
    lambda e: e.__setitem__(qnn_name, e["jni/arm64-v8a/libsiren.so"]),
    r"Forbidden entry in AAR",
)

# 2. Forbidden model file (.gguf)
add_case(
    "forbidden_model_file",
    lambda e: e.__setitem__("assets/models/demo.gguf", b"GGUF"),
    r"Forbidden model/audio file in AAR: assets/models/demo\.gguf",
)

# 3. Forbidden tagger file
tagger_name = "assets/" + "tagger" + "." + "json"
add_case(
    "forbidden_tagger",
    lambda e: e.__setitem__(tagger_name, b"{}"),
    r"Forbidden entry in AAR",
)

# 4. Leaked libcdsprpc.so
add_case(
    "leaked_libcdsprpc",
    lambda e: e.__setitem__("jni/arm64-v8a/libcdsprpc.so", e["jni/arm64-v8a/libsiren.so"]),
    r"Leaked driver stub or DSP/STL library under jni/",
)

# 5. Leaked libvulkan.so
add_case(
    "leaked_libvulkan",
    lambda e: e.__setitem__("jni/arm64-v8a/libvulkan.so", e["jni/arm64-v8a/libsiren.so"]),
    r"Leaked driver stub or DSP/STL library under jni/",
)

# 6. DSP skeleton mistakenly placed under jni/
add_case(
    "dsp_under_jni",
    lambda e: e.__setitem__("jni/arm64-v8a/libsiren-htp-v75.so", b"\x7fELF"),
    r"Leaked driver stub or DSP/STL library under jni/",
)

# 7. Non-arm64 ABI under jni/
add_case(
    "extra_x86_64_abi",
    lambda e: e.__setitem__("jni/x86_64/libsiren.so", e["jni/arm64-v8a/libsiren.so"]),
    r"Unsupported ABI or path under jni/",
)

# 8. 4 KiB PT_LOAD alignment regression
add_case(
    "bad_pt_load_align",
    lambda e: e.__setitem__(
        "jni/arm64-v8a/libsiren.so",
        patch_first_pt_load_align(e["jni/arm64-v8a/libsiren.so"], 4096),
    ),
    r"PT_LOAD\[\d+\] alignment 4096 must be a power of 2 >= 16384",
)

# 9. Disallowed DT_NEEDED entry
add_case(
    "disallowed_dt_needed",
    lambda e: e.__setitem__(
        "jni/arm64-v8a/libsiren.so",
        patch_dynstr_bytes(e["jni/arm64-v8a/libsiren.so"], b"libm.so\x00", b"libz.so\x00"),
    ),
    r"disallowed DT_NEEDED entry: libz\.so",
)

# 10. Missing required siren_* export / unexpected export
add_case(
    "renamed_export",
    lambda e: e.__setitem__(
        "jni/arm64-v8a/libsiren.so",
        patch_dynstr_bytes(e["jni/arm64-v8a/libsiren.so"], b"siren_resume\x00", b"other_resume\x00"),
    ),
    r"missing exported siren_\* symbols: \['siren_resume'\]",
)

# 11. Build-machine path leak inside libsiren.so
leak_bytes = b"/" + b"home" + b"/builder/secret"
add_case(
    "build_path_leak",
    lambda e: e.__setitem__("jni/arm64-v8a/libsiren.so", e["jni/arm64-v8a/libsiren.so"] + leak_bytes),
    r"contains build-machine path leak",
)

# 12. Permission added to AndroidManifest.xml
add_case(
    "manifest_permission",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        e["AndroidManifest.xml"].replace(
            b"<application",
            b'<uses-permission android:name="android.permission.INTERNET" />\n  <application',
        ),
    ),
    r"must declare no permissions",
)

# 12b. WAKE_LOCK permission added to AndroidManifest.xml
add_case(
    "manifest_wake_lock_permission",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        e["AndroidManifest.xml"].replace(
            b"<application",
            b'<uses-permission android:name="android.permission.WAKE_LOCK" />\n  <application',
        ),
    ),
    r"must declare no permissions",
)

# 13. Missing libcdsprpc.so in AndroidManifest.xml
add_case(
    "manifest_missing_cdsprpc",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        e["AndroidManifest.xml"].replace(b"libcdsprpc.so", b"libother.so"),
    ),
    r"missing <uses-native-library android:name=\"libcdsprpc\.so\"",
)

# 14. Missing LICENSE attribution in classes.jar
add_case(
    "missing_license",
    lambda e: e.__setitem__(
        "classes.jar",
        modify_jar(e["classes.jar"], lambda j: j.pop("META-INF/siren/LICENSE", None)),
    ),
    r"Missing attribution file in classes\.jar: META-INF/siren/LICENSE",
)

# 15. Missing ProGuard keep rule
add_case(
    "missing_proguard_keep",
    lambda e: e.__setitem__("proguard.txt", b"# empty\n"),
    r"proguard\.txt does not keep dev\.azaeldrm\.siren\.NativeCore",
)

# 16. Bundled siren.json model manifest rejected
add_case(
    "forbidden_siren_manifest",
    lambda e: e.__setitem__("assets/models/siren.json", b"{}"),
    r"Forbidden entry in AAR: assets/models/siren\.json",
)

# 17. Hexagon DSP checks (when Hexagon enabled)
if hexagon_enabled:
    add_case(
        "bad_dsp_sha256",
        lambda e: e.__setitem__("assets/siren/dsp/libsiren-htp-v75.so.sha256", ("0" * 64 + "\n").encode()),
        r"Hexagon DSP SHA-256 mismatch",
    )
    add_case(
        "unexpected_dsp_entry",
        lambda e: e.__setitem__("assets/dsp/other.so", b"\x7fELF"),
        r"Unexpected DSP asset entry",
    )

passed = 0
for name, transform, expected_regex in cases:
    entries = dict(base_entries)
    transform(entries)
    bad_aar = write_aar(name, entries)
    cmd = [self_script]
    if not hexagon_enabled:
        cmd.append("--no-hexagon")
    cmd.extend(["--header", header_path, bad_aar])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode == 0:
        print(f"FAIL self-test [{name}]: tampered AAR unexpectedly PASSED", file=sys.stderr)
        sys.exit(1)
    if not re.search(expected_regex, combined):
        print(
            f"FAIL self-test [{name}]: failed for unexpected reason.\n"
            f"  expected: {expected_regex}\n  got:\n{combined}",
            file=sys.stderr,
        )
        sys.exit(1)
    passed += 1
    print(f"  SELF-TEST OK [{passed}/{len(cases)}]: {name}")

print(f"=== All {passed} verify-aar.sh self-test cases PASSED ===")
