# SPDX-License-Identifier: MIT
# Adapted from Roar (MIT)
"""Verifies one Siren Android Models AAR (android-models) and optional tampered self-tests.

Arguments:
  verify_models.py <models-aar>
  verify_models.py --self-test <models-aar> <tmp-dir> <verify-aar.sh>
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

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

ALLOWED_PERMISSIONS = frozenset(
    {
        "android.permission.INTERNET",
        "android.permission.ACCESS_NETWORK_STATE",
    }
)

FORBIDDEN_RELEASE_BYTECODE_MARKERS = (
    b"http://" + b"127.0.0.1",
    b"http://" + b"localhost",
    b"LocalModelServer",
    b"LocalTestDownloadHost",
)


def verify_models_aar(aar_path: str) -> list[str]:
    errors: list[str] = []
    print(f"=== Verifying Models AAR: {aar_path} ===")
    try:
        zf = zipfile.ZipFile(aar_path, "r")
    except Exception as exc:
        return [f"Cannot open models AAR as ZIP: {exc}"]

    with zf:
        names = zf.namelist()
        name_set = set(names)

        # 1. Zero forbidden proprietary, test-app, or bundled model entries.
        forbidden_hits = 0
        for n in names:
            for pat in FORBIDDEN_ENTRY_PATTERNS:
                if pat.search(n):
                    errors.append(f"Forbidden entry in models AAR: {n}")
                    forbidden_hits += 1
                    break
            if MODEL_EXT_RE.search(n):
                errors.append(f"Bundled model/audio file in models AAR: {n}")
                forbidden_hits += 1
        if forbidden_hits == 0:
            print("  OK [1/5]: Zero forbidden proprietary, test-app, or bundled model entries")

        # 2. Zero native libraries or DSP assets (models AAR is pure Kotlin).
        native_hits = [
            n
            for n in names
            if (n.startswith("jni/") and not n.endswith("/"))
            or n.lower().endswith(".so")
            or (n.startswith("assets/siren/dsp/") and not n.endswith("/"))
            or (n.startswith("assets/dsp/") and not n.endswith("/"))
        ]
        if native_hits:
            for nh in native_hits:
                errors.append(f"Models AAR must not contain native/DSP library: {nh}")
        else:
            print("  OK [2/5]: Zero native libraries or DSP assets in models AAR")

        # 3. AndroidManifest.xml declares ONLY INTERNET and ACCESS_NETWORK_STATE permissions.
        if "AndroidManifest.xml" not in name_set:
            errors.append("Missing AndroidManifest.xml in models AAR")
        else:
            try:
                root = ET.fromstring(zf.read("AndroidManifest.xml").decode("utf-8"))
                ns = "{http://schemas.android.com/apk/res/android}"
                declared: set[str] = set()
                manifest_ok = True
                for tag in ("uses-permission", "uses-permission-sdk-23"):
                    for elem in root.iter(tag):
                        perm = elem.attrib.get(f"{ns}name", "<unnamed>")
                        declared.add(perm)
                        if perm not in ALLOWED_PERMISSIONS:
                            errors.append(f"Models AAR declares disallowed permission {tag}: {perm}")
                            manifest_ok = False
                missing_perms = sorted(ALLOWED_PERMISSIONS - declared)
                if missing_perms:
                    errors.append(f"Models AAR missing required permission(s): {missing_perms}")
                    manifest_ok = False
                for app in root.iter("application"):
                    if app.attrib.get(f"{ns}usesCleartextTraffic", "").lower() == "true":
                        errors.append("Models AAR manifest must not enable usesCleartextTraffic")
                        manifest_ok = False
                    if f"{ns}networkSecurityConfig" in app.attrib:
                        errors.append("Models AAR manifest must not declare networkSecurityConfig")
                        manifest_ok = False
                if manifest_ok:
                    print("  OK [3/5]: AndroidManifest.xml declares only INTERNET and ACCESS_NETWORK_STATE")
            except Exception as exc:
                errors.append(f"Failed to parse models AndroidManifest.xml: {exc}")

        # 4. classes.jar has SirenModels, GeneratedCatalog, MIT attributions, no core duplication,
        #    and zero test-only HTTP exceptions.
        if "classes.jar" not in name_set:
            errors.append("Missing classes.jar in models AAR")
        else:
            jar_bytes = zf.read("classes.jar")
            try:
                jar_zf = zipfile.ZipFile(io.BytesIO(jar_bytes), "r")
            except Exception as exc:
                errors.append(f"Failed to read classes.jar in models AAR: {exc}")
                jar_zf = None

            if jar_zf is not None:
                with jar_zf:
                    jar_names = jar_zf.namelist()
                    jar_set = set(jar_names)
                    jar_ok = True
                    for req in (
                        "dev/azaeldrm/siren/SirenModels.class",
                        "dev/azaeldrm/siren/GeneratedCatalog.class",
                        "dev/azaeldrm/siren/ModelUrlPolicy.class",
                    ):
                        if req not in jar_set:
                            errors.append(f"models classes.jar missing {req}")
                            jar_ok = False
                    if "dev/azaeldrm/siren/Siren.class" in jar_set:
                        errors.append("models classes.jar must not duplicate android-core Siren.class")
                        jar_ok = False
                    for attr in ("META-INF/siren-models/LICENSE", "META-INF/siren-models/NOTICE", "META-INF/siren-models/LICENSES.md"):
                        if attr not in jar_set:
                            errors.append(f"Missing attribution file in models classes.jar: {attr}")
                            jar_ok = False
                        elif len(jar_zf.read(attr).strip()) == 0:
                            errors.append(f"Empty attribution file in models classes.jar: {attr}")
                            jar_ok = False
                    if jar_ok:
                        print(f"  OK [4/5]: classes.jar present ({len(jar_bytes)} bytes) with SirenModels API and MIT attributions")

                    # 5. Release bytecode carries zero test-only HTTP loopback exceptions.
                    http_leak = False
                    for entry in jar_names:
                        if not entry.endswith(".class"):
                            continue
                        raw = jar_zf.read(entry)
                        for marker in FORBIDDEN_RELEASE_BYTECODE_MARKERS:
                            if marker in raw:
                                errors.append(
                                    f"Test-only HTTP exception marker {marker.decode('ascii', errors='replace')!r} "
                                    f"leaked into release class {entry}"
                                )
                                http_leak = True
                    if not http_leak:
                        print("  OK [5/5]: Release classes contain zero test-only HTTP exceptions")

    return errors


def run_self_test(aar_path: str, tmp_dir: str, self_script: str) -> int:
    with zipfile.ZipFile(aar_path, "r") as zf:
        base_entries = {info.filename: zf.read(info.filename) for info in zf.infolist() if not info.is_dir()}

    def write_aar(name: str, entries: dict[str, bytes]) -> str:
        out = str(Path(tmp_dir) / f"models-{name}.aar")
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
            for k, v in entries.items():
                out_zf.writestr(k, v)
        return out

    def edit_manifest(entries: dict[str, bytes], fn) -> None:
        text = entries["AndroidManifest.xml"].decode("utf-8")
        entries["AndroidManifest.xml"] = fn(text).encode("utf-8")

    def edit_classes_jar(entries: dict[str, bytes], fn) -> None:
        with zipfile.ZipFile(io.BytesIO(entries["classes.jar"]), "r") as jar_in:
            jar_map = {i.filename: jar_in.read(i.filename) for i in jar_in.infolist() if not i.is_dir()}
        fn(jar_map)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as jar_out:
            for k, v in jar_map.items():
                jar_out.writestr(k, v)
        entries["classes.jar"] = buf.getvalue()

    cases: list[tuple[str, object, str]] = [
        (
            "disallowed_permission",
            lambda e: edit_manifest(
                e,
                lambda s: s.replace(
                    "<manifest",
                    "<manifest",
                ).replace(
                    "</manifest>",
                    '  <uses-permission android:name="android.permission.RECORD_AUDIO" />\n</manifest>',
                ),
            ),
            r"Models AAR declares disallowed permission.*RECORD_AUDIO",
        ),
        (
            "bundled_model_file",
            lambda e: e.__setitem__("assets/demo.gguf", b"GGUF"),
            r"Bundled model/audio file in models AAR: assets/demo\.gguf",
        ),
        (
            "leaked_native_so",
            lambda e: e.__setitem__("jni/arm64-v8a/libsiren.so", b"\x7fELF"),
            r"Models AAR must not contain native/DSP library: jni/arm64-v8a/libsiren\.so",
        ),
        (
            "missing_license",
            lambda e: edit_classes_jar(e, lambda j: j.pop("META-INF/siren-models/LICENSE", None)),
            r"Missing attribution file in models classes\.jar: META-INF/siren-models/LICENSE",
        ),
        (
            "leaked_http_test_exception",
            lambda e: edit_classes_jar(
                e,
                lambda j: j.__setitem__(
                    "dev/azaeldrm/siren/LeakedTest.class",
                    b"\xca\xfe\xba\xbe" + b"http://" + b"127.0.0.1:8080/m.gguf",
                ),
            ),
            r"Test-only HTTP exception marker.*leaked into release class",
        ),
    ]

    passed = 0
    for name, transform, expected_regex in cases:
        entries = dict(base_entries)
        transform(entries)  # type: ignore[operator]
        bad_aar = write_aar(name, entries)
        proc = subprocess.run(
            [self_script, "--models", bad_aar],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode == 0:
            print(f"FAIL models self-test [{name}]: tampered AAR unexpectedly PASSED", file=sys.stderr)
            return 1
        if not re.search(expected_regex, combined):
            print(
                f"FAIL models self-test [{name}]: failed for unexpected reason.\n"
                f"  expected: {expected_regex}\n  got:\n{combined}",
                file=sys.stderr,
            )
            return 1
        passed += 1
        print(f"  MODELS SELF-TEST OK [{passed}/{len(cases)}]: {name}")

    print(f"=== All {passed} models verify-aar.sh self-test cases PASSED ===")
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        return run_self_test(sys.argv[2], sys.argv[3], sys.argv[4])
    aar_path = sys.argv[1]
    errors = verify_models_aar(aar_path)
    if errors:
        print("", file=sys.stderr)
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"=== Models AAR verification FAILED ({len(errors)} error(s)) ===", file=sys.stderr)
        return 1
    print(f"=== Models AAR verification PASSED: {aar_path} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
