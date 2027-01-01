"""Hygiene rules: banned files, C++/CMake/ggml, licences, words, Gradle, notices."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from .repo import (
    EXPLANATION_DOCS,
    EXPLANATION_DOCS_TAGGER,
    POLICY_EXPLANATION_RE,
    Violation,
    filter_ignored,
    logical_lines,
    read_text_if_text,
)

RULE_FORBIDDEN_FILES = "forbidden-files"
RULE_NO_GGML_OR_CPP = "no-ggml-or-cpp"
RULE_FORBIDDEN_LICENCES = "forbidden-licences"
RULE_FORBIDDEN_WORDS = "forbidden-words"
RULE_GRADLE_NO_DAEMON = "gradle-no-daemon"
RULE_GRADLE_WRAPPER_PIN = "gradle-wrapper-pin"
RULE_DSP_NOTICES = "dsp-notices"
RULE_AGENT_FILES = "agent-files"
RULE_IGNORE_FILES = "ignore-files"
RULE_SINGLE_HOMES = "single-homes"

RULES = (
    RULE_FORBIDDEN_FILES,
    RULE_NO_GGML_OR_CPP,
    RULE_FORBIDDEN_LICENCES,
    RULE_FORBIDDEN_WORDS,
    RULE_GRADLE_NO_DAEMON,
    RULE_GRADLE_WRAPPER_PIN,
    RULE_DSP_NOTICES,
    RULE_AGENT_FILES,
    RULE_IGNORE_FILES,
    RULE_SINGLE_HOMES,
)

AGENT_ALT_FILE_RE = re.compile(r"(?:^|/)(?:claude(?:\.local)?|gemini)\.md$", re.IGNORECASE)

REQUIRED_BUILD_IGNORES = (
    "target/x",
    "build/x",
    "build-host/x",
    ".cxx/x",
    ".gradle/x",
    ".kotlin/x",
    "dist/x",
    "out/x",
    ".local/x",
    ".toolchain/x",
    "scripts/__pycache__/x",
)
ALLOWED_SEARCH_NOISE_RE = re.compile(
    r"^(?:Cargo\.lock|(?:.+/)?[^/]+\.lock|tests/fixtures/[^/]+/manifest\.json|tests/fixtures/.+\.(?:f32|i32))$"
)

SHARED_SCRIPT_HELPER_HOME = "scripts/lib/toolchain.sh"
SHARED_SCRIPT_HELPER_RE = re.compile(
    r"^\s*(?:function\s+)?(?:siren_repo_root|siren_sdk_root|siren_find_cargo|siren_find_ndk|siren_default_jobs)\s*\(\)",
    re.MULTILINE,
)
SINGLE_ROOT_DIRS = frozenset({"shaders", "dsp"})

FORBIDDEN_EXACT_NAMES = frozenset(
    {
        "tagger.json",
        "libcdsprpc.so",
        "libvulkan.so",
    }
)
FORBIDDEN_PATH_SUBSTRINGS = (
    "hexagon_sdk",
    "libqnn",
    "qnn-runtime",
)
FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".so",
        ".a",
        ".dll",
        ".dylib",
        ".gguf",
        ".safetensors",
        ".onnx",
        ".wav",
        ".mp3",
        ".pcm",
        ".jks",
        ".keystore",
        ".p12",
        ".apk",
        ".aab",
        ".aar",
    }
)
VERSIONED_SO_RE = re.compile(r"\.so(?:\.\d+)+$", re.IGNORECASE)

CPP_EXTENSIONS = frozenset({".cpp", ".cc", ".cxx", ".hpp", ".hxx", ".hh"})
GGML_OR_LLAMA_RE = re.compile(r"\bggml\b|\bllama\.cpp\b", re.IGNORECASE)
GGUF_TOKENIZER_KEY_ALLOW_FILE = "crates/siren-core/src/tokenizer_bpe.rs"
ALLOWED_GGUF_TOKENIZER_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.normalizer.lowercase",
    "tokenizer.ggml.clean_spaces",
)
ALLOWED_GGUF_TOKENIZER_KEY_DECL_RE = re.compile(
    r'^\s*const KEY_[A-Z0-9_]+:\s*&str\s*=\s*"(?:'
    + "|".join(re.escape(key) for key in ALLOWED_GGUF_TOKENIZER_KEYS)
    + r')";\s*$'
)

GPL_RE = re.compile(r"\b(?:A?G|LG)PL(?:v?\d+(?:\.\d+)*)?\b", re.IGNORECASE)
FORBIDDEN_LICENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CC-BY-NC", re.compile(r"CC[\s_-]*BY[\s_-]*NC", re.IGNORECASE)),
    ("non-commercial", re.compile(r"\bnon[\s-]?commercial\b", re.IGNORECASE)),
    ("llama-voice.cpp", re.compile(r"llama-voice\.cpp", re.IGNORECASE)),
    ("ArifiLabs", re.compile(r"\barifilabs\b", re.IGNORECASE)),
)
PIN_LICENCE_FORBIDDEN_RE = re.compile(
    r"\b(?:A?G|LG)PL(?:v?\d+(?:\.\d+)*)?\b|\bNC\b|\bproprietary\b",
    re.IGNORECASE,
)

FORBIDDEN_WORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("espeak", re.compile(r"\bespeak(?:-ng)?\b", re.IGNORECASE)),
    ("llama-voice.cpp", re.compile(r"llama-voice\.cpp", re.IGNORECASE)),
    ("ArifiLabs", re.compile(r"\barifilabs\b", re.IGNORECASE)),
    ("libQnn", re.compile(r"libqnn", re.IGNORECASE)),
    ("onnxruntime", re.compile(r"\bonnxruntime\b", re.IGNORECASE)),
    ("Hexagon_SDK", re.compile(r"hexagon_sdk", re.IGNORECASE)),
)
TAGGER_JSON_RE = re.compile(r"tagger\.json", re.IGNORECASE)
PINS_USE_WITHOUT_TAGGER_RE = re.compile(
    r'^\s*"use"\s*:\s*".*\bwithout\s+tagger\.json\b.*"',
    re.IGNORECASE,
)
HOME_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./-])/(?:home|Users|srv)/[A-Za-z0-9._-]+/")
EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
ALLOWED_EMAIL_DOMAINS = frozenset(
    {
        "users.noreply.github.com",
        "example.com",
        "example.org",
        "example.net",
        "swmansion.com",
    }
)
ALLOWED_EXACT_EMAILS = frozenset({"git@github.com"})
IGNORED_EMAIL_TLDS = re.compile(
    r"^(?:png|jpg|jpeg|webp|svg|gif|so|a|h|c|rs|toml|md|py|sh)$",
    re.IGNORECASE,
)

GRADLEW_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\./|\.\\)?gradlew(?:\.bat)?(?![A-Za-z0-9_])")
GRADLEW_STOP_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\./|\.\\)?gradlew(?:\.bat)?(?![A-Za-z0-9_])[^\n;|&]*--stop(?![A-Za-z0-9_-])"
)
SHELL_SPLIT_RE = re.compile(r"&&|\|\||;|\|")

DSP_HEADER_EXEMPT_NAMES = frozenset({"exports.map", "imports-allowlist.txt", "README.md"})
DSP_CODE_EXTENSIONS = frozenset(
    {
        ".c",
        ".h",
        ".inc",
        ".inl",
        ".s",
        ".asm",
        ".ld",
        ".idl",
        ".py",
        ".sh",
        ".bash",
        ".mk",
    }
)
DSP_CODE_FILENAMES = frozenset({"Makefile"})
LICENCE_HEADER_RE = re.compile(r"SPDX-License-Identifier|Copyright", re.IGNORECASE)

LLVM_EXCEPTIONS_MARKER = "---- LLVM Exceptions to the Apache 2.0 License ----"


def _is_gradle_checked_file(rel: str, text: str) -> bool:
    p = PurePosixPath(rel)
    suffix = p.suffix.lower()
    if suffix in {".sh", ".bash", ".gradle", ".kts"}:
        return True
    if rel.startswith(".github/workflows/") and suffix in {".yml", ".yaml"}:
        return True
    if text.startswith("#!"):
        first_line = text.splitlines()[0].lower()
        if any(sh in first_line for sh in ("/sh", " sh", "bash", "zsh", "dash")):
            return True
    return False


def _is_dsp_code_file(rel: str, text: str) -> bool:
    p = PurePosixPath(rel)
    if p.name in DSP_HEADER_EXEMPT_NAMES:
        return False
    if p.name in DSP_CODE_FILENAMES or p.suffix.lower() in DSP_CODE_EXTENSIONS:
        return True
    return text.startswith("#!")


def check_forbidden_files(
    files: list[str],
    tracked: list[str],
    violations: list[Violation],
) -> None:
    for rel in files:
        p = PurePosixPath(rel)
        name_lower = p.name.lower()
        rel_lower = rel.lower()

        if name_lower in FORBIDDEN_EXACT_NAMES:
            violations.append(Violation(RULE_FORBIDDEN_FILES, rel, f"forbidden filename '{p.name}'"))
        if name_lower == "hmx-utils.h" and rel != "dsp/include/hmx-utils.h":
            violations.append(
                Violation(
                    RULE_FORBIDDEN_FILES,
                    rel,
                    "hmx-utils.h is only allowed at dsp/include/hmx-utils.h",
                )
            )
        for token in FORBIDDEN_PATH_SUBSTRINGS:
            if token in rel_lower:
                violations.append(
                    Violation(
                        RULE_FORBIDDEN_FILES,
                        rel,
                        f"forbidden path component matching '{token}'",
                    )
                )
        ext = p.suffix.lower()
        if ext in FORBIDDEN_EXTENSIONS:
            violations.append(Violation(RULE_FORBIDDEN_FILES, rel, f"forbidden file extension '{ext}'"))
        elif VERSIONED_SO_RE.search(name_lower):
            violations.append(
                Violation(
                    RULE_FORBIDDEN_FILES,
                    rel,
                    "forbidden versioned shared library (.so.*)",
                )
            )

    for rel in tracked:
        if rel == ".local" or rel.startswith(".local/"):
            violations.append(
                Violation(
                    RULE_FORBIDDEN_FILES,
                    rel,
                    "tracked file under .local/ is forbidden",
                )
            )


def check_no_ggml_or_cpp_paths(files: list[str], violations: list[Violation]) -> None:
    for rel in files:
        p = PurePosixPath(rel)
        ext = p.suffix.lower()
        name_lower = p.name.lower()
        if ext in CPP_EXTENSIONS:
            violations.append(Violation(RULE_NO_GGML_OR_CPP, rel, f"forbidden C++ file extension '{ext}'"))
        if name_lower == "cmakelists.txt" or ext == ".cmake":
            violations.append(Violation(RULE_NO_GGML_OR_CPP, rel, "forbidden CMake file"))
        if ext == ".patch":
            violations.append(Violation(RULE_NO_GGML_OR_CPP, rel, "forbidden .patch file"))


def check_pins_licences(
    root: Path,
    violations: list[Violation],
) -> dict[str, dict[str, object]] | None:
    pins_rel = "third_party/pins.json"
    pins_path = root / pins_rel
    if not pins_path.is_file():
        return None
    text = read_text_if_text(pins_path)
    if text is None:
        violations.append(Violation(RULE_FORBIDDEN_LICENCES, pins_rel, "pins.json is not valid text"))
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        violations.append(Violation(RULE_FORBIDDEN_LICENCES, pins_rel, f"invalid JSON: {exc}"))
        return None
    pins = data.get("pins")
    if not isinstance(pins, dict):
        violations.append(Violation(RULE_FORBIDDEN_LICENCES, pins_rel, "missing or invalid 'pins' object"))
        return None

    for key, entry in sorted(pins.items()):
        if not isinstance(entry, dict):
            violations.append(Violation(RULE_FORBIDDEN_LICENCES, pins_rel, f"pin '{key}' entry must be an object"))
            continue
        lic = entry.get("license")
        if not isinstance(lic, str) or not lic.strip():
            violations.append(
                Violation(RULE_FORBIDDEN_LICENCES, pins_rel, f"pin '{key}' missing non-empty 'license' field")
            )
            continue
        if PIN_LICENCE_FORBIDDEN_RE.search(lic) and "bison-exception-2.2" not in lic.lower():
            violations.append(
                Violation(RULE_FORBIDDEN_LICENCES, pins_rel, f"pin '{key}' has forbidden license '{lic}'")
            )

    dev_tools = data.get("dev_tools")
    if dev_tools is not None:
        if not isinstance(dev_tools, dict):
            violations.append(Violation(RULE_FORBIDDEN_LICENCES, pins_rel, "invalid 'dev_tools' object"))
        else:
            for key, entry in sorted(dev_tools.items()):
                if not isinstance(entry, dict):
                    violations.append(
                        Violation(RULE_FORBIDDEN_LICENCES, pins_rel, f"dev_tools '{key}' entry must be an object")
                    )
                    continue
                if entry.get("scope") != "dev-linter-only" or entry.get("shipped") is not False:
                    violations.append(
                        Violation(
                            RULE_FORBIDDEN_LICENCES,
                            pins_rel,
                            f"dev_tools '{key}' must have scope='dev-linter-only' and shipped=false",
                        )
                    )
                for field in ("version", "url", "license"):
                    val = entry.get(field)
                    if not isinstance(val, str) or not val.strip():
                        violations.append(
                            Violation(
                                RULE_FORBIDDEN_LICENCES,
                                pins_rel,
                                f"dev_tools '{key}' missing non-empty '{field}' field",
                            )
                        )
                sha = entry.get("sha256")
                if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
                    violations.append(
                        Violation(
                            RULE_FORBIDDEN_LICENCES,
                            pins_rel,
                            f"dev_tools '{key}' must have a 64-character lowercase hex 'sha256'",
                        )
                    )
    return pins


def _dev_tool_gpl_allowed_lines(text: str) -> set[int]:
    """Return 1-based line numbers of validated dev_tools 'license' fields in pins.json."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return set()
    dev_tools = data.get("dev_tools")
    if not isinstance(dev_tools, dict):
        return set()
    allowed_lics: set[str] = set()
    for entry in dev_tools.values():
        if (
            isinstance(entry, dict)
            and entry.get("scope") == "dev-linter-only"
            and entry.get("shipped") is False
            and isinstance(entry.get("license"), str)
        ):
            allowed_lics.add(entry["license"])
    if not allowed_lics:
        return set()

    allowed_lines: set[int] = set()
    in_dev_tools = False
    depth = 0
    for idx, line in enumerate(text.splitlines(), start=1):
        if not in_dev_tools:
            if re.match(r'^\s*"dev_tools"\s*:\s*\{', line):
                in_dev_tools = True
                depth = line.count("{") - line.count("}")
            continue
        depth += line.count("{") - line.count("}")
        m_lic = re.match(r'^\s*"license"\s*:\s*"([^"]+)"\s*,?\s*$', line)
        if m_lic and m_lic.group(1) in allowed_lics:
            allowed_lines.add(idx)
        if depth <= 0:
            in_dev_tools = False
    return allowed_lines


def check_file_contents(rel: str, text: str, lines: list[str], violations: list[Violation]) -> None:
    text_low = text.lower()

    # Rule: no-ggml-or-cpp (text references)
    if "ggml" in text_low or "llama.cpp" in text_low:
        for idx, line in enumerate(lines, start=1):
            if GGML_OR_LLAMA_RE.search(line):
                if rel in EXPLANATION_DOCS and POLICY_EXPLANATION_RE.search(line):
                    continue
                if rel == GGUF_TOKENIZER_KEY_ALLOW_FILE and ALLOWED_GGUF_TOKENIZER_KEY_DECL_RE.match(line):
                    continue
                violations.append(
                    Violation(RULE_NO_GGML_OR_CPP, rel, f"line {idx}: forbidden reference to ggml or llama.cpp")
                )

    # Rule: forbidden-licences
    if (
        "pl" in text_low
        or "nc" in text_low
        or "commercial" in text_low
        or "llama-voice.cpp" in text_low
        or "arifilabs" in text_low
    ):
        in_llvm_exceptions = False
        dev_tool_lines = _dev_tool_gpl_allowed_lines(text) if rel == "third_party/pins.json" else set()
        for idx, line in enumerate(lines, start=1):
            if rel == "LICENSES.md" and LLVM_EXCEPTIONS_MARKER in line:
                in_llvm_exceptions = True
            if rel == "LICENSES.md" and in_llvm_exceptions and GPL_RE.search(line) and "gplv2" in line.lower():
                continue

            if GPL_RE.search(line):
                line_lower = line.lower()
                allowed_bison = "bison-exception" in line_lower
                allowed_doc = rel in EXPLANATION_DOCS and bool(POLICY_EXPLANATION_RE.search(line))
                allowed_dev_tool = idx in dev_tool_lines
                if not allowed_bison and not allowed_doc and not allowed_dev_tool:
                    violations.append(
                        Violation(RULE_FORBIDDEN_LICENCES, rel, f"line {idx}: forbidden GPL/LGPL/AGPL marker")
                    )

            for label, pattern in FORBIDDEN_LICENCE_PATTERNS:
                if pattern.search(line):
                    if rel in EXPLANATION_DOCS and POLICY_EXPLANATION_RE.search(line):
                        continue
                    violations.append(
                        Violation(
                            RULE_FORBIDDEN_LICENCES, rel, f"line {idx}: forbidden licence/source marker '{label}'"
                        )
                    )

    # Rule: forbidden-words
    active_word_patterns = [
        (label, pat)
        for label, pat in FORBIDDEN_WORD_PATTERNS
        if label.lower() in text_low
    ]
    has_tagger = "tagger.json" in text_low
    has_home = any(root in text for root in ("/home/", "/Users/", "/srv/"))
    has_at = "@" in text
    if active_word_patterns or has_tagger or has_home or has_at:
        in_models = rel.startswith("models/")
        for idx, line in enumerate(lines, start=1):
            is_explanation: bool | None = None
            for label, pattern in active_word_patterns:
                if pattern.search(line):
                    if is_explanation is None:
                        is_explanation = bool(POLICY_EXPLANATION_RE.search(line))
                    if rel in EXPLANATION_DOCS and is_explanation:
                        continue
                    violations.append(Violation(RULE_FORBIDDEN_WORDS, rel, f"line {idx}: forbidden term '{label}'"))

            if has_tagger and TAGGER_JSON_RE.search(line):
                if is_explanation is None:
                    is_explanation = bool(POLICY_EXPLANATION_RE.search(line))
                allowed_tagger_doc = not in_models and rel in EXPLANATION_DOCS_TAGGER and is_explanation
                allowed_pins_use = rel == "third_party/pins.json" and bool(PINS_USE_WITHOUT_TAGGER_RE.match(line))
                if not allowed_tagger_doc and not allowed_pins_use:
                    violations.append(
                        Violation(RULE_FORBIDDEN_WORDS, rel, f"line {idx}: forbidden mention of 'tagger.json'")
                    )

            if has_home:
                m_home = HOME_PATH_RE.search(line)
                if m_home:
                    violations.append(
                        Violation(RULE_FORBIDDEN_WORDS, rel, f"line {idx}: personal home path '{m_home.group(0)}'")
                    )

            if has_at and "@" in line:
                for m_email in EMAIL_RE.finditer(line):
                    full_email = m_email.group(0).lower()
                    domain = m_email.group(2).lower()
                    tld = domain.rsplit(".", 1)[-1]
                    if full_email in ALLOWED_EXACT_EMAILS or IGNORED_EMAIL_TLDS.match(tld):
                        continue
                    if domain in ALLOWED_EMAIL_DOMAINS or domain.endswith(".users.noreply.github.com"):
                        continue
                    violations.append(
                        Violation(RULE_FORBIDDEN_WORDS, rel, f"line {idx}: private email address '{m_email.group(0)}'")
                    )

    # Rule: gradle-no-daemon
    if rel != "AGENTS.md" and "gradlew" in text:
        for idx, logical in logical_lines(text):
            stripped = logical.lstrip()
            if stripped.startswith(("#", "//")):
                continue
            if GRADLEW_STOP_RE.search(logical):
                violations.append(
                    Violation(RULE_GRADLE_NO_DAEMON, rel, f"line {idx}: forbidden 'gradlew --stop' invocation")
                )
        if _is_gradle_checked_file(rel, text):
            for idx, logical in logical_lines(text):
                stripped = logical.lstrip()
                if stripped.startswith(("#", "//")):
                    continue
                for segment in SHELL_SPLIT_RE.split(logical):
                    if GRADLEW_RE.search(segment) and "--no-daemon" not in segment:
                        violations.append(
                            Violation(
                                RULE_GRADLE_NO_DAEMON,
                                rel,
                                f"line {idx}: gradlew invocation missing '--no-daemon'",
                            )
                        )


def _pin_search_tokens(key: str, entry: object) -> list[str]:
    tokens: list[str] = [key, key.replace("_", "-"), key.replace("_", ".")]
    if isinstance(entry, dict):
        name = entry.get("name")
        if isinstance(name, str) and name.strip():
            clean = name.strip()
            tokens.append(clean)
            base = clean.split("(", 1)[0].strip()
            if len(base) >= 3:
                tokens.append(base)
        commit = entry.get("commit")
        if isinstance(commit, str) and len(commit) >= 12:
            tokens.append(commit)
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def check_dsp_notices(
    root: Path,
    files: list[str],
    pins: dict[str, dict[str, object]] | None,
    violations: list[Violation],
    cache: dict[str, str | None] | None = None,
) -> None:
    notice_text = (
        cache.get("NOTICE") if cache is not None and "NOTICE" in cache else read_text_if_text(root / "NOTICE")
    ) if (root / "NOTICE").is_file() else None
    licenses_text = (
        cache.get("LICENSES.md")
        if cache is not None and "LICENSES.md" in cache
        else read_text_if_text(root / "LICENSES.md")
    ) if (root / "LICENSES.md").is_file() else None

    dsp_files = [rel for rel in files if rel.startswith("dsp/")]
    for rel in dsp_files:
        text = cache.get(rel) if cache is not None and rel in cache else read_text_if_text(root / rel)
        if text is not None and _is_dsp_code_file(rel, text):
            head = "\n".join(text.splitlines()[:20])
            if not LICENCE_HEADER_RE.search(head):
                violations.append(
                    Violation(
                        RULE_DSP_NOTICES,
                        rel,
                        "missing 'SPDX-License-Identifier' or 'Copyright' in first 20 lines",
                    )
                )
        if licenses_text is None:
            violations.append(
                Violation(
                    RULE_DSP_NOTICES,
                    rel,
                    "LICENSES.md missing; cannot verify dsp/ provenance",
                )
            )
        elif rel not in licenses_text:
            violations.append(Violation(RULE_DSP_NOTICES, rel, "not referenced in LICENSES.md"))

    if pins is not None:
        if notice_text is None:
            violations.append(
                Violation(
                    RULE_DSP_NOTICES,
                    "NOTICE",
                    "NOTICE file missing while third_party/pins.json exists",
                )
            )
        if licenses_text is None:
            violations.append(
                Violation(
                    RULE_DSP_NOTICES,
                    "LICENSES.md",
                    "LICENSES.md file missing while third_party/pins.json exists",
                )
            )
        notice_low = notice_text.lower() if notice_text is not None else ""
        licenses_low = licenses_text.lower() if licenses_text is not None else ""
        for key, entry in sorted(pins.items()):
            tokens = _pin_search_tokens(key, entry)
            if notice_text is not None and not any(tok in notice_low for tok in tokens):
                violations.append(Violation(RULE_DSP_NOTICES, "NOTICE", f"pin '{key}' is not mentioned in NOTICE"))
            if licenses_text is not None and not any(tok in licenses_low for tok in tokens):
                violations.append(
                    Violation(RULE_DSP_NOTICES, "LICENSES.md", f"pin '{key}' is not mentioned in LICENSES.md")
                )


def check_agent_files(
    root: Path,
    files: list[str],
    symlinks: set[str],
    violations: list[Violation],
) -> None:
    if not (root / "AGENTS.md").is_file():
        violations.append(Violation(RULE_AGENT_FILES, "AGENTS.md", "missing canonical AGENTS.md"))
    for rel in files:
        if AGENT_ALT_FILE_RE.search(rel):
            violations.append(Violation(RULE_AGENT_FILES, rel, "use root AGENTS.md instead"))
    for rel in sorted(symlinks):
        violations.append(Violation(RULE_AGENT_FILES, rel, "symlink is not allowed"))


def check_ignore_files(
    root: Path,
    files: list[str],
    tracked: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None = None,
) -> None:
    checked_paths = tracked if tracked else files
    ignore_files = [rel for rel in files if PurePosixPath(rel).name == ".gitignore"]
    covered: set[str] = set()
    if not (root / ".gitignore").is_file():
        violations.append(Violation(RULE_IGNORE_FILES, ".gitignore", "missing .gitignore"))
    for gi_rel in ignore_files:
        text = cache.get(gi_rel) if cache is not None and gi_rel in cache else read_text_if_text(root / gi_rel)
        if text is None:
            continue
        prefix = gi_rel[: -len(".gitignore")]
        under_checked = [p[len(prefix) :] for p in checked_paths if p.startswith(prefix)]
        for rel_match in filter_ignored(text, under_checked):
            violations.append(
                Violation(RULE_IGNORE_FILES, gi_rel, f"matches tracked/source file '{prefix}{rel_match}'")
            )
        under_build = [p[len(prefix) :] for p in REQUIRED_BUILD_IGNORES if p.startswith(prefix)]
        for rel_match in filter_ignored(text, under_build):
            covered.add(prefix + rel_match)

    for probe in REQUIRED_BUILD_IGNORES:
        if probe not in covered:
            violations.append(
                Violation(RULE_IGNORE_FILES, ".gitignore", f"does not cover build/local path '{probe[:-1]}'")
            )

    search_ignore_path = root / ".ignore"
    if not search_ignore_path.is_file():
        violations.append(Violation(RULE_IGNORE_FILES, ".ignore", "missing .ignore"))
        return
    search_ignore_text = (
        cache.get(".ignore") if cache is not None and ".ignore" in cache else read_text_if_text(search_ignore_path)
    )
    if search_ignore_text is None:
        violations.append(Violation(RULE_IGNORE_FILES, ".ignore", ".ignore is not valid text"))
        return
    for rel in filter_ignored(search_ignore_text, files):
        if not ALLOWED_SEARCH_NOISE_RE.match(rel):
            violations.append(Violation(RULE_IGNORE_FILES, ".ignore", f"hides non-noise file '{rel}' from search"))


def check_single_homes(
    root: Path,
    files: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None = None,
) -> None:
    helper_home_path = root / SHARED_SCRIPT_HELPER_HOME
    if helper_home_path.is_file():
        helper_text = (
            (cache.get(SHARED_SCRIPT_HELPER_HOME) if cache is not None and SHARED_SCRIPT_HELPER_HOME in cache else read_text_if_text(helper_home_path))
            or ""
        )
        if not SHARED_SCRIPT_HELPER_RE.search(helper_text):
            violations.append(
                Violation(
                    RULE_SINGLE_HOMES,
                    SHARED_SCRIPT_HELPER_HOME,
                    "no longer defines shared script helpers",
                )
            )
    for rel in files:
        p = PurePosixPath(rel)
        if rel != SHARED_SCRIPT_HELPER_HOME and rel.startswith("scripts/") and p.suffix == ".sh":
            text = cache.get(rel) if cache is not None and rel in cache else read_text_if_text(root / rel)
            if text is not None:
                m = SHARED_SCRIPT_HELPER_RE.search(text)
                if m is not None:
                    violations.append(
                        Violation(
                            RULE_SINGLE_HOMES,
                            rel,
                            f"shared helper '{m.group(0).strip()}' belongs in {SHARED_SCRIPT_HELPER_HOME}",
                        )
                    )
        parent_parts = p.parts[:-1]
        for idx, part in enumerate(parent_parts):
            if idx > 0 and part in SINGLE_ROOT_DIRS:
                violations.append(
                    Violation(
                        RULE_SINGLE_HOMES,
                        rel,
                        f"nested '{part}/' directory; keep a single root '{part}/'",
                    )
                )
                break


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _parse_java_properties(text: str) -> dict[str, str]:
    props: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            continue
        if "=" in line:
            key, val = line.split("=", 1)
        elif ":" in line:
            key, val = line.split(":", 1)
        else:
            continue
        props[key.strip()] = val.strip().replace("\\:", ":")
    return props


def _load_gradle_toolchain_pins(root: Path) -> dict[str, str]:
    pins_path = root / "third_party/pins.json"
    if not pins_path.is_file():
        return {}
    text = read_text_if_text(pins_path)
    if text is None:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    tc = data.get("toolchain")
    if not isinstance(tc, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("gradle", "gradle_bin_sha256", "gradle_wrapper_jar_sha256"):
        val = tc.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    return out


def check_gradle_wrapper_pin(
    root: Path,
    files: list[str],
    violations: list[Violation],
    cache: dict[str, str | None] | None = None,
) -> None:
    wrapper_props = [rel for rel in files if PurePosixPath(rel).name == "gradle-wrapper.properties"]
    if not wrapper_props:
        return

    tc_pins = _load_gradle_toolchain_pins(root)
    pinned_ver = tc_pins.get("gradle")
    pinned_dist_sha = tc_pins.get("gradle_bin_sha256")
    pinned_jar_sha = tc_pins.get("gradle_wrapper_jar_sha256")

    for rel in wrapper_props:
        text = cache.get(rel) if cache is not None and rel in cache else read_text_if_text(root / rel)
        if text is None:
            violations.append(
                Violation(RULE_GRADLE_WRAPPER_PIN, rel, "gradle-wrapper.properties is not valid text")
            )
            continue
        props = _parse_java_properties(text)
        dist_url = props.get("distributionUrl", "")
        if not dist_url.startswith("https://"):
            violations.append(
                Violation(RULE_GRADLE_WRAPPER_PIN, rel, "distributionUrl must use https://")
            )
        if props.get("validateDistributionUrl", "").lower() != "true":
            violations.append(
                Violation(RULE_GRADLE_WRAPPER_PIN, rel, "must set validateDistributionUrl=true")
            )
        dist_sha = props.get("distributionSha256Sum", "").lower()
        if not _SHA256_RE.match(dist_sha):
            violations.append(
                Violation(
                    RULE_GRADLE_WRAPPER_PIN,
                    rel,
                    "missing or invalid 64-hex distributionSha256Sum pin",
                )
            )
        else:
            if pinned_ver and f"gradle-{pinned_ver}-bin.zip" not in dist_url:
                violations.append(
                    Violation(
                        RULE_GRADLE_WRAPPER_PIN,
                        rel,
                        f"distributionUrl does not match pinned Gradle version '{pinned_ver}' in third_party/pins.json",
                    )
                )
            if pinned_dist_sha and dist_sha != pinned_dist_sha.lower():
                violations.append(
                    Violation(
                        RULE_GRADLE_WRAPPER_PIN,
                        rel,
                        f"distributionSha256Sum ({dist_sha}) does not match third_party/pins.json ({pinned_dist_sha})",
                    )
                )

        jar_rel = str(PurePosixPath(rel).with_name("gradle-wrapper.jar"))
        jar_path = root / jar_rel
        if not jar_path.is_file():
            violations.append(
                Violation(RULE_GRADLE_WRAPPER_PIN, jar_rel, "missing gradle-wrapper.jar alongside properties")
            )
        elif pinned_jar_sha:
            actual_jar_sha = hashlib.sha256(jar_path.read_bytes()).hexdigest()
            if actual_jar_sha != pinned_jar_sha.lower():
                violations.append(
                    Violation(
                        RULE_GRADLE_WRAPPER_PIN,
                        jar_rel,
                        f"gradle-wrapper.jar SHA-256 ({actual_jar_sha}) does not match third_party/pins.json ({pinned_jar_sha})",
                    )
                )
