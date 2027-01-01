#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare and verify the local Hugging Face mirror staging folder (.local/mirror/)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

ALLOWED_SHARE_LICENSES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "CC0-1.0",
    }
)
BANNED_NAME = "tag" + "ger.json"
PERSONAL_PATH_RE = re.compile(r"(?:/" + "home" + r"|/" + "Users" + r")/[A-Za-z0-9._-]+/")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CATALOG_REL = "models/catalog.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_catalog(catalog_path: Path) -> dict[str, object]:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != 1 or not isinstance(data.get("models"), list):
        raise ValueError(f"invalid catalog format in {catalog_path}")
    return data


def _human_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _render_model_card(models: list[dict[str, object]]) -> str:
    lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "  - en",
        "tags:",
        "  - text-to-speech",
        "  - tts",
        "  - on-device",
        "  - android",
        "  - siren",
        "---",
        "",
        "# Siren On-Device TTS Model Mirror",
        "",
        "Pinned model files and pronunciation assets for `siren`, an open-source, pure-Rust on-device",
        "text-to-speech engine for Android.",
        "",
        "Every file in this mirror carries a permissive licence allowing redistribution (Apache-2.0 or MIT)",
        "and is pinned by exact byte size and SHA-256 digest in `SHA256SUMS.txt` and `models/catalog.json`.",
        "",
        "## Included Models",
        "",
        "| Model ID | Name | Languages | Files | Total Size | Licence(s) |",
        "|---|---|---|---:|---:|---|",
    ]
    for m in models:
        files: dict[str, dict[str, object]] = m["files"]  # type: ignore[assignment]
        total = sum(int(meta["size"]) for meta in files.values())
        lics = sorted({str(meta.get("license") or m["license"]) for meta in files.values()})
        langs = ", ".join(str(x) for x in m.get("languages", []))  # type: ignore[union-attr]
        lines.append(
            f"| `{m['id']}` | {m['name']} | {langs} | {len(files)} | {_human_size(total)} | {', '.join(lics)} |"
        )

    lines.extend(
        [
            "",
            "## Per-File Provenance and Licences",
            "",
            "| Path | Size | Licence | Upstream Source |",
            "|---|---:|---|---|",
        ]
    )
    for m in models:
        mid = str(m["id"])
        files = m["files"]  # type: ignore[assignment]
        for _role, meta in files.items():
            rel = f"{mid}/{meta['path']}"
            lic = str(meta.get("license") or m["license"])
            src = str(meta.get("source") or "upstream publisher")
            lines.append(f"| `{rel}` | {int(meta['size'])} | {lic} | {src} |")

    lines.extend(
        [
            "",
            "## Notices and Verification",
            "",
            "- Full third-party attribution notices are in `NOTICE` and full licence texts are in `LICENSES.md`.",
            "- Verify all model binaries with `sha256sum -c SHA256SUMS.txt`.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_notice(models: list[dict[str, object]]) -> str:
    lines = [
        "Siren Model Mirror — Third-Party Attribution Notices",
        "====================================================",
        "",
        "Full licence texts are in LICENSES.md beside this file.",
        "",
        "Included models and upstream sources:",
    ]
    for m in models:
        mid = str(m["id"])
        files: dict[str, dict[str, object]] = m["files"]  # type: ignore[assignment]
        sources = sorted({str(meta.get("source") or "upstream publisher") for meta in files.values()})
        lics = sorted({str(meta.get("license") or m["license"]) for meta in files.values()})
        lines.append(f"  - {mid} ({m['name']}): {', '.join(lics)}")
        for src in sources:
            lines.append(f"      source: {src}")
    lines.extend(
        [
            "",
            "Redistribution terms:",
            "  - Kokoro-82M weights: hexgrad/Kokoro-82M (Apache-2.0), converted to F16 GGUF by siren.",
            "  - English pronunciation lexicons (en-us, en-gb): derived from hexgrad/misaki (Apache-2.0) via Phonemis v0.4.0.",
            "  - Protophone neural G2P models (en-us, en-gb): software-mansion-labs/Phonemis v0.4.0 (MIT, Copyright (c) 2026 IgorSwat).",
            "  - Phonon 31M English model and voices: gradium/phonon-31m-en & gradium/phonon-voices (Apache-2.0).",
            "  - Soprano 1.1 80M weights: ekwek/Soprano-1.1-80M (Apache-2.0).",
            "",
        ]
    )
    return "\n".join(lines)


def _render_licenses(root: Path) -> str:
    # Reuse the repository's canonical Apache-2.0 and MIT texts from LICENSES.md & LICENSE.
    mit_text = (root / "LICENSE").read_text(encoding="utf-8").strip()
    phonemis_mit_text = mit_text.replace(
        "Copyright (c) 2026 siren contributors",
        "Copyright (c) 2026 IgorSwat",
    )
    repo_licenses = (root / "LICENSES.md").read_text(encoding="utf-8")
    apache_marker = "                                 Apache License"
    llvm_exc_marker = "---- LLVM Exceptions to the Apache 2.0 License ----"
    start = repo_licenses.find(apache_marker)
    end = repo_licenses.find(llvm_exc_marker)
    if start < 0 or end < 0 or end <= start:
        raise RuntimeError("could not extract Apache-2.0 text from LICENSES.md")
    apache_text = repo_licenses[start:end].strip()

    return "\n".join(
        [
            "# Siren Model Mirror — Licences",
            "",
            "All files distributed in this mirror are licensed under either the Apache License 2.0",
            "or the MIT License as recorded per file in `README.md` and `NOTICE`.",
            "",
            "## Apache License 2.0",
            "",
            "Applies to Kokoro-82M weights, hexgrad/misaki English lexicons, Phonon 31M weights and voices,",
            "and Soprano 1.1 80M weights.",
            "",
            "```",
            apache_text,
            "```",
            "",
            "## MIT License — Protophone G2P Models (software-mansion-labs/Phonemis v0.4.0)",
            "",
            "Applies to `phonemizer_en_us.bin` and `phonemizer_en_gb.bin`.",
            "",
            "```",
            phonemis_mit_text,
            "```",
            "",
            "## MIT License — Siren Manifests and Mirror Metadata",
            "",
            "Applies to `siren.json` manifests, `README.md`, `NOTICE`, and `SHA256SUMS.txt`.",
            "",
            "```",
            mit_text,
            "```",
            "",
        ]
    )


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_mirror(root: Path, mirror_dir: Path, source_roots: dict[str, Path]) -> int:
    data = load_catalog(root / CATALOG_REL)
    models: list[dict[str, object]] = data["models"]  # type: ignore[assignment]

    # Validate every source file, digest, and manifest BEFORE touching mirror_dir.
    planned_links: list[tuple[Path, str]] = []
    planned_manifests: list[tuple[Path, str]] = []
    sha_lines: list[str] = []
    for m in models:
        mid = str(m["id"])
        src_root = source_roots.get(mid)
        if src_root is None or not src_root.is_dir():
            print(f"ERROR: missing local source directory for model '{mid}': {src_root}", file=sys.stderr)
            return 1
        files: dict[str, dict[str, object]] = m["files"]  # type: ignore[assignment]
        for role, meta in sorted(files.items(), key=lambda kv: str(kv[1]["path"])):
            rel_path = str(meta["path"])
            src_file = src_root / rel_path
            if not src_file.is_file() or src_file.is_symlink():
                print(f"ERROR: missing or symlinked source file for {mid}/{role}: {src_file}", file=sys.stderr)
                return 1
            expected_size = int(meta["size"])
            expected_sha = str(meta["sha256"]).lower()
            actual_size = src_file.stat().st_size
            actual_sha = sha256_file(src_file)
            if actual_size != expected_size or actual_sha != expected_sha:
                print(
                    f"ERROR: source file mismatch for {mid}/{rel_path}: "
                    f"size={actual_size}/{expected_size} sha={actual_sha}/{expected_sha}",
                    file=sys.stderr,
                )
                return 1
            planned_links.append((src_file, f"{mid}/{rel_path}"))
            sha_lines.append(f"{expected_sha}  {mid}/{rel_path}")

        manifest_rel = m.get("manifest")
        if isinstance(manifest_rel, str) and manifest_rel:
            src_manifest = root / manifest_rel
            if not src_manifest.is_file() or src_manifest.is_symlink():
                print(f"ERROR: missing manifest {manifest_rel} for {mid}", file=sys.stderr)
                return 1
            planned_manifests.append((src_manifest, f"{mid}/siren.json"))

    model_card = _render_model_card(models)
    notice = _render_notice(models)
    licenses = _render_licenses(root)

    if mirror_dir.exists():
        shutil.rmtree(mirror_dir)
    mirror_dir.mkdir(parents=True, exist_ok=True)

    for src_file, rel_dst in planned_links:
        _link_or_copy(src_file, mirror_dir / rel_dst)
    for src_manifest, rel_dst in planned_manifests:
        dst_manifest = mirror_dir / rel_dst
        dst_manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_manifest, dst_manifest)

    (mirror_dir / "README.md").write_text(model_card, encoding="utf-8")
    (mirror_dir / "NOTICE").write_text(notice, encoding="utf-8")
    (mirror_dir / "LICENSES.md").write_text(licenses, encoding="utf-8")
    (mirror_dir / "SHA256SUMS.txt").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")
    print(f"Staged mirror in {mirror_dir} ({len(sha_lines)} model files)")
    return 0


def check_mirror(root: Path, mirror_dir: Path, catalog_path: Path | None = None) -> list[str]:
    errors: list[str] = []
    cat_file = catalog_path or (root / CATALOG_REL)
    if not cat_file.is_file():
        return [f"missing catalog: {cat_file}"]
    if not mirror_dir.is_dir():
        return [f"missing mirror directory: {mirror_dir}"]

    try:
        data = load_catalog(cat_file)
    except Exception as exc:
        return [f"invalid catalog {cat_file}: {exc}"]

    models: list[dict[str, object]] = data["models"]  # type: ignore[assignment]
    expected_files: set[str] = {"README.md", "NOTICE", "LICENSES.md", "SHA256SUMS.txt"}
    expected_sha_map: dict[str, str] = {}

    for m in models:
        mid = str(m["id"])
        model_lic = str(m.get("license") or "").strip()
        if model_lic not in ALLOWED_SHARE_LICENSES:
            errors.append(f"model '{mid}': licence '{model_lic}' is not in mirror sharing allowlist")

        files: dict[str, dict[str, object]] = m["files"]  # type: ignore[assignment]
        for role, meta in sorted(files.items()):
            rel_path = str(meta["path"])
            file_lic = str(meta.get("license") or model_lic).strip()
            if file_lic not in ALLOWED_SHARE_LICENSES:
                errors.append(
                    f"model '{mid}' file '{role}' ({rel_path}): licence '{file_lic}' does not allow mirror sharing"
                )
            mirror_rel = f"{mid}/{rel_path}"
            expected_files.add(mirror_rel)
            expected_sha = str(meta["sha256"]).lower()
            expected_size = int(meta["size"])
            expected_sha_map[mirror_rel] = expected_sha

            full = mirror_dir / mirror_rel
            if full.is_symlink():
                errors.append(f"symlink not allowed in mirror: {mirror_rel}")
                continue
            if not full.is_file():
                errors.append(f"missing mirror file: {mirror_rel}")
                continue
            actual_size = full.stat().st_size
            if actual_size != expected_size:
                errors.append(f"size mismatch for {mirror_rel}: got {actual_size}, expected {expected_size}")
                continue
            actual_sha = sha256_file(full)
            if actual_sha != expected_sha:
                errors.append(f"SHA-256 mismatch for {mirror_rel}: got {actual_sha}, expected {expected_sha}")

        manifest_rel = m.get("manifest")
        if isinstance(manifest_rel, str) and manifest_rel:
            man_mirror_rel = f"{mid}/siren.json"
            expected_files.add(man_mirror_rel)
            dst_man = mirror_dir / man_mirror_rel
            src_man = root / manifest_rel
            if dst_man.is_symlink():
                errors.append(f"symlink not allowed in mirror: {man_mirror_rel}")
            elif not dst_man.is_file():
                errors.append(f"missing model manifest in mirror: {man_mirror_rel}")
            elif src_man.is_file() and dst_man.read_bytes() != src_man.read_bytes():
                errors.append(f"mirror manifest {man_mirror_rel} differs from {manifest_rel}")

    # Check required metadata docs and SHA256SUMS.txt.
    for doc_name in ("README.md", "NOTICE", "LICENSES.md", "SHA256SUMS.txt"):
        doc_path = mirror_dir / doc_name
        if doc_path.is_symlink():
            errors.append(f"symlink not allowed in mirror: {doc_name}")
            continue
        if not doc_path.is_file():
            errors.append(f"missing required mirror file: {doc_name}")
            continue
        text = doc_path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            errors.append(f"empty required mirror file: {doc_name}")
            continue
        if PERSONAL_PATH_RE.search(text):
            errors.append(f"personal path leaked in mirror file: {doc_name}")
        if EMAIL_RE.search(text):
            errors.append(f"email address leaked in mirror file: {doc_name}")
        if BANNED_NAME in text.lower():
            errors.append(f"forbidden filename reference in mirror file: {doc_name}")
        if doc_name in ("README.md", "NOTICE"):
            for m in models:
                mid = str(m["id"])
                if mid not in text:
                    errors.append(f"mirror {doc_name} does not mention model '{mid}'")

    sums_path = mirror_dir / "SHA256SUMS.txt"
    if sums_path.is_file():
        parsed_sums: dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                errors.append(f"malformed line in SHA256SUMS.txt: {line!r}")
                continue
            parsed_sums[parts[1].strip()] = parts[0].strip().lower()
        if parsed_sums != expected_sha_map:
            missing_s = sorted(set(expected_sha_map) - set(parsed_sums))
            extra_s = sorted(set(parsed_sums) - set(expected_sha_map))
            diff_s = sorted(k for k in set(expected_sha_map) & set(parsed_sums) if parsed_sums[k] != expected_sha_map[k])
            if missing_s:
                errors.append(f"SHA256SUMS.txt missing entries: {missing_s[:5]}")
            if extra_s:
                errors.append(f"SHA256SUMS.txt unexpected entries: {extra_s[:5]}")
            if diff_s:
                errors.append(f"SHA256SUMS.txt hash mismatch for: {diff_s[:5]}")

    # Walk actual mirror tree: forbid symlinks, banned filenames, and unexpected extra files.
    for path in sorted(mirror_dir.rglob("*")):
        rel = path.relative_to(mirror_dir).as_posix()
        if path.is_symlink():
            errors.append(f"symlink not allowed in mirror: {rel}")
            continue
        if not path.is_file():
            continue
        name_low = PurePosixPath(rel).name.lower()
        if name_low == BANNED_NAME:
            errors.append(f"forbidden file in mirror: {rel}")
        elif rel not in expected_files:
            errors.append(f"unexpected extra file in mirror: {rel}")

    return errors


def run_self_test(root: Path) -> int:
    with tempfile.TemporaryDirectory(prefix="siren-mirror-selftest-") as td:
        base = Path(td)
        payload = b"synthetic-mirror-model-payload"
        payload_sha = hashlib.sha256(payload).hexdigest()

        def make_fixture() -> tuple[Path, Path]:
            f_dir = base / "case"
            if f_dir.exists():
                shutil.rmtree(f_dir)
            m_dir = f_dir / "mirror"
            (m_dir / "demo-v1").mkdir(parents=True, exist_ok=True)
            (m_dir / "demo-v1" / "model.bin").write_bytes(payload)
            (m_dir / "README.md").write_text("# Demo\n- demo-v1\n", encoding="utf-8")
            (m_dir / "NOTICE").write_text("demo-v1 Apache-2.0\n", encoding="utf-8")
            (m_dir / "LICENSES.md").write_text("Apache-2.0\n", encoding="utf-8")
            (m_dir / "SHA256SUMS.txt").write_text(f"{payload_sha}  demo-v1/model.bin\n", encoding="utf-8")
            cat = f_dir / "catalog.json"
            cat.write_text(
                json.dumps(
                    {
                        "format": 1,
                        "models": [
                            {
                                "id": "demo-v1",
                                "family": "fake",
                                "name": "Demo",
                                "languages": ["en-US"],
                                "license": "Apache-2.0",
                                "published": True,
                                "default_voice": "v1",
                                "files": {
                                    "model": {
                                        "path": "model.bin",
                                        "size": len(payload),
                                        "sha256": payload_sha,
                                        "license": "Apache-2.0",
                                    }
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            return m_dir, cat

        m_ok, c_ok = make_fixture()
        errs = check_mirror(root, m_ok, c_ok)
        if errs:
            print(f"FAIL mirror self-test baseline failed: {errs}", file=sys.stderr)
            return 1

        cases = [
            (
                "corrupt_file_hash",
                lambda m, _c: (m / "demo-v1" / "model.bin").write_bytes(b"X" + payload[1:]),
                "SHA-256 mismatch",
            ),
            (
                "missing_file",
                lambda m, _c: (m / "demo-v1" / "model.bin").unlink(),
                "missing mirror file",
            ),
            (
                "planted_banned_file",
                lambda m, _c: (m / "demo-v1" / BANNED_NAME).write_text("{}", encoding="utf-8"),
                "forbidden file in mirror",
            ),
            (
                "missing_notice",
                lambda m, _c: (m / "NOTICE").unlink(),
                "missing required mirror file: NOTICE",
            ),
            (
                "non_shareable_license",
                lambda _m, c: c.write_text(
                    c.read_text(encoding="utf-8").replace("Apache-2.0", "CC-BY-" + "NC-4.0"),
                    encoding="utf-8",
                ),
                "not in mirror sharing allowlist",
            ),
            (
                "unexpected_extra_file",
                lambda m, _c: (m / "stray.txt").write_text("oops", encoding="utf-8"),
                "unexpected extra file in mirror",
            ),
            (
                "symlink_in_mirror",
                lambda m, _c: (
                    (m / "demo-v1" / "model.bin").unlink(),
                    (m / "demo-v1" / "model.bin").symlink_to(m / "NOTICE"),
                ),
                "symlink not allowed in mirror",
            ),
        ]

        for idx, (name, mutate, expect) in enumerate(cases, start=1):
            m_dir, c_path = make_fixture()
            mutate(m_dir, c_path)
            got = check_mirror(root, m_dir, c_path)
            if not got or not any(expect in e for e in got):
                print(
                    f"FAIL mirror self-test [{name}]: expected '{expect}', got {got}",
                    file=sys.stderr,
                )
                return 1
            print(f"  MIRROR SELF-TEST OK [{idx}/{len(cases)}]: {name}")

    print(f"=== All {len(cases)} check-mirror.sh self-test cases PASSED ===")
    return 0


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Prepare or verify .local/mirror/ for siren.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--mirror", type=Path, default=None)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--kokoro-src", type=Path, default=None)
    parser.add_argument("--phonon-src", type=Path, default=None)
    parser.add_argument("--soprano-src", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    mirror_dir = (args.mirror or (root / ".local/mirror")).resolve()

    if args.prepare:
        scratch_candidates = [root / ".local/scratch", root.parent.parent / "scratch"]
        scratch = next((p for p in scratch_candidates if p.is_dir()), root / ".local/scratch")
        sources = {
            "kokoro-82m": args.kokoro_src or (scratch / "kokoro-model"),
            "phonon-31m-en": args.phonon_src or (scratch / "phonon-model"),
            "soprano-1.1-80m": args.soprano_src or (scratch / "soprano"),
        }
        rc = prepare_mirror(root, mirror_dir, sources)
        if rc != 0:
            return rc

    should_check_mirror = args.prepare or args.mirror is not None or not args.self_test or mirror_dir.is_dir()
    if should_check_mirror:
        errors = check_mirror(root, mirror_dir)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            print(f"=== Mirror verification FAILED ({len(errors)} error(s)) ===", file=sys.stderr)
            return 1
        print(f"=== Mirror verification PASSED: {mirror_dir} ===")

    if args.self_test:
        return run_self_test(root)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
