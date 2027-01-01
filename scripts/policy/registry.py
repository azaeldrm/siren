"""Registry and isolation rules: single pin home, family isolation, cross-family deps."""

from __future__ import annotations

import re

from .repo import Violation

RULE_SINGLE_PIN_HOME = "single-pin-home"
RULE_FAMILY_ISOLATION = "family-isolation"
RULE_NO_CROSS_FAMILY_DEPS = "no-cross-family-deps"

RULES = (
    RULE_SINGLE_PIN_HOME,
    RULE_FAMILY_ISOLATION,
    RULE_NO_CROSS_FAMILY_DEPS,
)

FAMILY_NAMES = ("kokoro", "phonon", "soprano")
FAMILY_NAME_RE = re.compile(r"\b(kokoro|phonon|soprano)\b", re.IGNORECASE)

SOURCE_ARCHIVE_URL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("codeload.github.com", re.compile(r"codeload\.github\.com", re.IGNORECASE)),
    (
        "github.com archive URL",
        re.compile(r"github\.com/[^/\s]+/[^/\s]+/archive/", re.IGNORECASE),
    ),
    (
        "github.com release download URL",
        re.compile(
            r"github\.com/[^/\s]+/[^/\s]+/releases/download/",
            re.IGNORECASE,
        ),
    ),
)
MODEL_DOWNLOAD_URL_RE = re.compile(
    r"huggingface\.co/[^/\s]+/[^/\s]+/resolve/",
    re.IGNORECASE,
)


GENERATED_CATALOG_REL = "android-models/src/main/java/dev/azaeldrm/siren/GeneratedCatalog.kt"


def _is_family_isolated_path(rel: str) -> bool:
    if rel == GENERATED_CATALOG_REL:
        return False
    return (
        rel.startswith("include/")
        or rel.startswith("crates/siren-core/src/")
        or rel.startswith("crates/siren-cpu/src/")
        or (rel.startswith("crates/siren-engine/src/") and rel != "crates/siren-engine/src/registry.rs")
        or rel.startswith("crates/siren-hexagon/src/")
        or rel.startswith("crates/siren-vulkan/src/")
        or rel.startswith("crates/siren-abi/src/")
        or rel.startswith("android-core/")
        or rel.startswith("android-models/")
        or rel.startswith("apps/")
    )


def check_file_contents(rel: str, lines: list[str], violations: list[Violation], text: str = "") -> None:
    if not text:
        text = "\n".join(lines)
    text_low = text.lower()

    # Rule: single-pin-home
    if rel != "third_party/pins.json" and ("github.com" in text_low or "huggingface.co/" in text_low):
        for idx, line in enumerate(lines, start=1):
            for label, pattern in SOURCE_ARCHIVE_URL_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        Violation(
                            RULE_SINGLE_PIN_HOME,
                            rel,
                            f"line {idx}: {label} outside third_party/pins.json",
                        )
                    )
            if rel not in ("models/catalog.json", GENERATED_CATALOG_REL) and MODEL_DOWNLOAD_URL_RE.search(line):
                violations.append(
                    Violation(
                        RULE_SINGLE_PIN_HOME,
                        rel,
                        f"line {idx}: model download URL outside models/catalog.json",
                    )
                )

    has_family = any(name in text_low for name in FAMILY_NAMES)
    if not has_family:
        return

    # Rule: family-isolation
    if _is_family_isolated_path(rel):
        for idx, line in enumerate(lines, start=1):
            for m_name in FAMILY_NAME_RE.finditer(line):
                violations.append(
                    Violation(
                        RULE_FAMILY_ISOLATION,
                        rel,
                        f"line {idx}: family name '{m_name.group(1)}' not allowed here",
                    )
                )

    # Rule: no-cross-family-deps
    m_fam_dir = re.match(r"^crates/siren-families/src/([^/]+)/", rel)
    if m_fam_dir is not None:
        own_family = m_fam_dir.group(1).lower()
        for idx, line in enumerate(lines, start=1):
            for m_name in FAMILY_NAME_RE.finditer(line):
                other = m_name.group(1).lower()
                if other != own_family:
                    violations.append(
                        Violation(
                            RULE_NO_CROSS_FAMILY_DEPS,
                            rel,
                            f"line {idx}: references another family '{m_name.group(1)}'",
                        )
                    )
