#!/usr/bin/env python3
"""Validate models/catalog.json for pinned addresses, sizes, hashes, licences, and generated Kotlin."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy.repo import Violation, read_text_if_text

RULE_MODEL_CATALOG = "model-catalog"
RULES = (RULE_MODEL_CATALOG,)

CATALOG_REL = "models/catalog.json"
GENERATED_CATALOG_REL = "android-models/src/main/java/dev/azaeldrm/siren/GeneratedCatalog.kt"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
ALLOWED_LICENSES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "CC0-1.0",
    }
)
FLOATING_REFS = frozenset({"main", "master", "head"})
REF_SEGMENT_KINDS = frozenset({"resolve", "blob", "raw", "archive", "media"})


def _is_safe_rel_path(value: object, *, allow_manifest: bool = False) -> bool:
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value:
        return False
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or "." in p.parts:
        return False
    leaf = p.name.lower()
    if leaf == ("tag" + "ger.json"):
        return False
    if allow_manifest:
        return True
    return leaf not in ("siren.json", "siren.json.tmp") and not leaf.endswith(".part")


def _kt_str(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def collect_file_urls(meta: dict[str, object]) -> list[str]:
    urls: list[str] = []
    primary = meta.get("url")
    if isinstance(primary, str) and primary:
        urls.append(primary)
    extra = meta.get("urls")
    if isinstance(extra, list):
        for item in extra:
            if isinstance(item, str) and item and item not in urls:
                urls.append(item)
    return urls


def render_catalog_kotlin(root: Path) -> str:
    catalog_path = root / CATALOG_REL
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    models = data.get("models", [])

    lines: list[str] = [
        "// SPDX-License-Identifier: MIT",
        "// Generated from models/catalog.json by scripts/gen-catalog.py — do not edit.",
        "package dev.azaeldrm.siren",
        "",
        "internal object GeneratedCatalog {",
        "  val entries: List<CatalogEntry> = listOf(",
    ]

    for entry in models:
        model_id = str(entry["id"])
        family = str(entry["family"])
        name = str(entry["name"])
        languages = [str(lang) for lang in entry.get("languages", [])]
        model_license = str(entry["license"])
        default_voice = str(entry["default_voice"])
        published = bool(entry["published"])
        files_map: dict[str, dict[str, object]] = entry["files"]

        voices: list[dict[str, object]] = []
        manifest_rel = entry.get("manifest")
        if isinstance(manifest_rel, str) and manifest_rel:
            manifest_path = root / manifest_rel
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                raw_voices = manifest.get("voices")
                if isinstance(raw_voices, list):
                    voices = [v for v in raw_voices if isinstance(v, dict)]
        if not voices:
            raw_voices = entry.get("voices")
            if isinstance(raw_voices, list):
                voices = [v for v in raw_voices if isinstance(v, dict)]
        if not voices:
            default_lang = languages[0] if languages else "en-US"
            voices = [{"id": default_voice, "name": default_voice, "language": default_lang}]

        total_bytes = sum(int(meta["size"]) for meta in files_map.values())

        lines.append("    CatalogEntry(")
        lines.append(f"      id = {_kt_str(model_id)},")
        lines.append(f"      family = {_kt_str(family)},")
        lines.append(f"      name = {_kt_str(name)},")
        langs_kt = ", ".join(_kt_str(lang) for lang in languages)
        lines.append(f"      languages = listOf({langs_kt}),")
        lines.append(f"      license = {_kt_str(model_license)},")
        lines.append(f"      defaultVoice = {_kt_str(default_voice)},")
        lines.append(f"      published = {'true' if published else 'false'},")
        lines.append("      files = listOf(")
        for role, meta in files_map.items():
            file_urls = collect_file_urls(meta)
            file_license = str(meta.get("license") or model_license)
            file_source = str(meta.get("source") or "")
            lines.append("        CatalogFile(")
            lines.append(f"          role = {_kt_str(role)},")
            lines.append(f"          path = {_kt_str(str(meta['path']))},")
            if file_urls:
                lines.append("          urls = listOf(")
                for u in file_urls:
                    lines.append(f"            {_kt_str(u)},")
                lines.append("          ),")
            else:
                lines.append("          urls = emptyList(),")
            lines.append(f"          size = {int(meta['size'])}L,")
            lines.append(f"          sha256 = {_kt_str(str(meta['sha256']).lower())},")
            lines.append(f"          license = {_kt_str(file_license)},")
            lines.append(f"          source = {_kt_str(file_source)},")
            lines.append("        ),")
        lines.append("      ),")
        lines.append("      voices = listOf(")
        for v in voices:
            vid = str(v["id"])
            vname = str(v.get("name") or vid)
            vlang = str(v.get("language") or (languages[0] if languages else "en-US"))
            vfile = v.get("file")
            if isinstance(vfile, str) and vfile:
                lines.append(
                    f"        CatalogVoice({_kt_str(vid)}, {_kt_str(vname)}, {_kt_str(vlang)}, {_kt_str(vfile)}),"
                )
            else:
                lines.append(
                    f"        CatalogVoice({_kt_str(vid)}, {_kt_str(vname)}, {_kt_str(vlang)}, null),"
                )
        lines.append("      ),")
        lines.append(f"      totalBytes = {total_bytes}L,")
        lines.append("    ),")

    lines.append("  )")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _is_loopback_host(host: str) -> bool:
    return (
        host == "localhost"
        or host.endswith(".localhost")
        or host == "::1"
        or host == "0.0.0.0"
        or host.startswith("127.")
    )


def _check_single_url(url: object, ctx: str, violations: list[Violation]) -> bool:
    if not isinstance(url, str) or not url or any(ch.isspace() for ch in url):
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL must be a non-empty https:// address without spaces")
        )
        return False
    parsed = urlsplit(url)
    if parsed.scheme != "https":
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL must be an https:// address")
        )
        return False
    if parsed.username is not None or parsed.password is not None:
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL must not embed credentials")
        )
        return False
    try:
        port = parsed.port
    except ValueError:
        violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL has invalid port"))
        return False
    if port not in (None, 443):
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL must use default HTTPS port 443")
        )
        return False
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or _is_loopback_host(host):
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL host is missing or loopback")
        )
        return False
    segments = [seg for seg in parsed.path.split("/") if seg]
    if not segments or any(seg in (".", "..") for seg in segments):
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL path is empty or contains dot segments")
        )
        return False

    for i in range(len(segments) - 1):
        if segments[i].lower() in REF_SEGMENT_KINDS and segments[i + 1].lower() in FLOATING_REFS:
            violations.append(
                Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: URL uses a floating ref instead of a pinned commit")
            )
            return False

    if host == "huggingface.co" or host.endswith(".huggingface.co"):
        ref_idx = next((i for i, seg in enumerate(segments) if seg.lower() in ("resolve", "raw")), -1)
        if ref_idx < 0 or ref_idx + 2 >= len(segments) or not HEX40_RE.match(segments[ref_idx + 1]):
            violations.append(
                Violation(
                    RULE_MODEL_CATALOG,
                    CATALOG_REL,
                    f"{ctx}: Hugging Face resolve/raw URL must pin a 40-char commit SHA",
                )
            )
            return False
    if host == "media.githubusercontent.com" and (
        len(segments) < 5 or segments[0].lower() != "media" or not HEX40_RE.match(segments[3])
    ):
        violations.append(
            Violation(
                RULE_MODEL_CATALOG,
                CATALOG_REL,
                f"{ctx}: GitHub media URL must pin a 40-char commit SHA",
            )
        )
        return False
    if host == "raw.githubusercontent.com" and (len(segments) < 4 or not HEX40_RE.match(segments[2])):
        violations.append(
            Violation(
                RULE_MODEL_CATALOG,
                CATALOG_REL,
                f"{ctx}: GitHub raw URL must pin a 40-char commit SHA",
            )
        )
        return False
    return True


def _check_file_urls(meta: dict[str, object], published: bool, ctx: str, violations: list[Violation]) -> None:
    primary = meta.get("url")
    extra = meta.get("urls")
    valid_count = 0

    if primary is not None and _check_single_url(primary, ctx, violations):
        valid_count += 1

    if extra is not None:
        if not isinstance(extra, list):
            violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: 'urls' must be a list of https:// URLs"))
        else:
            for item in extra:
                if _check_single_url(item, ctx, violations):
                    valid_count += 1

    if published and valid_count == 0:
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: published model requires at least one pinned https:// URL")
        )


def _check_manifest_match(
    root: Path,
    entry: dict[str, object],
    model_id: str,
    violations: list[Violation],
) -> None:
    manifest_rel = entry.get("manifest")
    if manifest_rel is None:
        return
    if not _is_safe_rel_path(manifest_rel, allow_manifest=True):
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': invalid 'manifest' path")
        )
        return
    manifest_path = root / str(manifest_rel)
    if not manifest_path.is_file():
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': missing manifest '{manifest_rel}'")
        )
        return
    text = read_text_if_text(manifest_path)
    if text is None:
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': manifest '{manifest_rel}' is not text")
        )
        return
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as exc:
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': invalid manifest JSON: {exc}")
        )
        return
    if not isinstance(manifest, dict):
        violations.append(
            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': manifest must be an object")
        )
        return

    for field in ("id", "family", "license", "published", "default_voice"):
        if field in manifest and manifest.get(field) != entry.get(field):
            violations.append(
                Violation(
                    RULE_MODEL_CATALOG,
                    CATALOG_REL,
                    f"model '{model_id}': '{field}' differs from {manifest_rel}",
                )
            )

    cat_files = entry.get("files")
    man_files = manifest.get("files")
    if isinstance(cat_files, dict) and isinstance(man_files, dict):
        for extra_name in sorted(set(cat_files) - set(man_files)):
            violations.append(
                Violation(
                    RULE_MODEL_CATALOG,
                    CATALOG_REL,
                    f"model '{model_id}': file '{extra_name}' present in catalog but missing from {manifest_rel}",
                )
            )
        for fname, mmeta in sorted(man_files.items()):
            cmeta = cat_files.get(fname)
            if not isinstance(cmeta, dict) or not isinstance(mmeta, dict):
                violations.append(
                    Violation(
                        RULE_MODEL_CATALOG,
                        CATALOG_REL,
                        f"model '{model_id}': file '{fname}' missing or invalid vs {manifest_rel}",
                    )
                )
                continue
            for field in ("path", "size", "sha256"):
                if cmeta.get(field) != mmeta.get(field):
                    violations.append(
                        Violation(
                            RULE_MODEL_CATALOG,
                            CATALOG_REL,
                            f"model '{model_id}': file '{fname}.{field}' differs from {manifest_rel}",
                        )
                    )


def check_catalog(root: Path, violations: list[Violation]) -> None:
    catalog_path = root / CATALOG_REL
    if not catalog_path.is_file():
        return
    text = read_text_if_text(catalog_path)
    if text is None:
        violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, "catalog.json is not valid text"))
        return
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"invalid JSON: {exc}"))
        return

    if not isinstance(data, dict) or data.get("format") != 1:
        violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, "expected object with format == 1"))
        return

    models = data.get("models")
    if not isinstance(models, list) or not models:
        violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, "'models' must be a non-empty list"))
        return

    before_count = len(violations)
    seen_ids: set[str] = set()
    for idx, entry in enumerate(models):
        if not isinstance(entry, dict):
            violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"models[{idx}] must be an object"))
            continue

        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            violations.append(
                Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"models[{idx}] missing non-empty 'id'")
            )
            continue
        if model_id in seen_ids:
            violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"duplicate model id '{model_id}'"))
        seen_ids.add(model_id)

        for field in ("family", "name", "default_voice"):
            val = entry.get(field)
            if not isinstance(val, str) or not val.strip():
                violations.append(
                    Violation(
                        RULE_MODEL_CATALOG,
                        CATALOG_REL,
                        f"model '{model_id}': missing non-empty '{field}'",
                    )
                )

        published = entry.get("published")
        if not isinstance(published, bool):
            violations.append(
                Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': 'published' must be boolean")
            )
            published = False

        lic = entry.get("license")
        if not isinstance(lic, str) or not lic.strip():
            violations.append(
                Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': missing non-empty 'license'")
            )
        elif lic not in ALLOWED_LICENSES:
            violations.append(
                Violation(
                    RULE_MODEL_CATALOG,
                    CATALOG_REL,
                    f"model '{model_id}': forbidden license '{lic}' (not in permissive allowlist)",
                )
            )

        files = entry.get("files")
        if not isinstance(files, dict) or not files:
            violations.append(
                Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"model '{model_id}': 'files' must be a non-empty object")
            )
        else:
            seen_paths: set[str] = set()
            for fname, meta in sorted(files.items()):
                ctx = f"model '{model_id}' file '{fname}'"
                if not isinstance(meta, dict):
                    violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: entry must be an object"))
                    continue
                rel_path = meta.get("path")
                if not _is_safe_rel_path(rel_path):
                    violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: invalid relative 'path'"))
                elif isinstance(rel_path, str):
                    if rel_path in seen_paths:
                        violations.append(
                            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: duplicate file path '{rel_path}'")
                        )
                    seen_paths.add(rel_path)
                size = meta.get("size")
                if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                    violations.append(Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: 'size' must be a positive int"))
                sha = meta.get("sha256")
                if not isinstance(sha, str) or not SHA256_RE.match(sha):
                    violations.append(
                        Violation(
                            RULE_MODEL_CATALOG,
                            CATALOG_REL,
                            f"{ctx}: 'sha256' must be 64 lowercase hex characters",
                        )
                    )
                if "license" in meta:
                    flic = meta.get("license")
                    if not isinstance(flic, str) or not flic.strip():
                        violations.append(
                            Violation(RULE_MODEL_CATALOG, CATALOG_REL, f"{ctx}: missing non-empty 'license'")
                        )
                    elif flic not in ALLOWED_LICENSES:
                        violations.append(
                            Violation(
                                RULE_MODEL_CATALOG,
                                CATALOG_REL,
                                f"{ctx}: forbidden license '{flic}' (not in permissive allowlist)",
                            )
                        )
                _check_file_urls(meta, published, ctx, violations)

        _check_manifest_match(root, entry, model_id, violations)

    # Verify generated Kotlin catalog matches models/catalog.json byte-for-byte whenever android-models exists.
    gen_path = root / GENERATED_CATALOG_REL
    if len(violations) == before_count and ((root / "android-models").is_dir() or gen_path.exists()):
        if not gen_path.is_file():
            violations.append(
                Violation(
                    RULE_MODEL_CATALOG,
                    GENERATED_CATALOG_REL,
                    "missing generated catalog; run scripts/gen-catalog.py",
                )
            )
        else:
            expected = render_catalog_kotlin(root)
            actual = read_text_if_text(gen_path)
            if actual != expected:
                violations.append(
                    Violation(
                        RULE_MODEL_CATALOG,
                        GENERATED_CATALOG_REL,
                        "generated catalog is stale; run scripts/gen-catalog.py",
                    )
                )


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Validate models/catalog.json.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--check", action="store_true", help="Exit non-zero if catalog is invalid.")
    args = parser.parse_args(argv)

    violations: list[Violation] = []
    check_catalog(args.root.resolve(), violations)
    if violations:
        for v in violations:
            print(v.format())
        print(f"FAIL: {len(violations)} catalog violation(s)")
        return 1
    print("OK: model catalog checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
