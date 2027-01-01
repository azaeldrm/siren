#!/usr/bin/env python3
"""Tests for scripts/policy/registry.py."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.policy.fixture import PolicyTestCase, write


class RegistryPolicyTests(PolicyTestCase):
    # Rule: single-pin-home
    def test_single_pin_home_archive_url_outside_pins(self) -> None:
        write(
            self.root,
            "scripts/fetch.sh",
            "#!/bin/sh\ncurl -O https://codeload.github.com/org/repo/tar.gz/deadbeef\n",
        )
        self.assertRuleViolation("single-pin-home", "scripts/fetch.sh")

    def test_single_pin_home_hf_url_outside_catalog(self) -> None:
        write(
            self.root,
            "scripts/fetch.sh",
            "#!/bin/sh\ncurl -O https://huggingface.co/org/model/resolve/main/m.bin\n",
        )
        self.assertRuleViolation("single-pin-home", "scripts/fetch.sh")

    # Rule: family-isolation
    def test_family_isolation_in_engine(self) -> None:
        write(self.root, "crates/siren-engine/src/dispatch.rs", "// special case for kokoro\n")
        self.assertRuleViolation("family-isolation", "crates/siren-engine/src/dispatch.rs")

    def test_family_isolation_in_include(self) -> None:
        write(self.root, "include/extra.h", "// soprano helper\n")
        self.assertRuleViolation("family-isolation", "include/extra.h")

    def test_family_isolation_in_apps(self) -> None:
        write(self.root, "apps/demo/Main.kt", 'val name = "phonon"\n')
        self.assertRuleViolation("family-isolation", "apps/demo/Main.kt")

    # Rule: no-cross-family-deps
    def test_no_cross_family_reference(self) -> None:
        write(
            self.root,
            "crates/siren-families/src/kokoro/helper.rs",
            "// borrowed from phonon\n",
        )
        self.assertRuleViolation("no-cross-family-deps", "crates/siren-families/src/kokoro/helper.rs")

    # Rule: model-catalog
    def test_model_catalog_rejects_floating_ref(self) -> None:
        path = self.root / "models/catalog.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"][0]["files"]["model"]["url"] = "https://huggingface.co/org/m/resolve/main/demo.gguf"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.assertRuleViolation("model-catalog", "models/catalog.json")

    def test_model_catalog_rejects_published_without_url(self) -> None:
        path = self.root / "models/catalog.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"][0]["published"] = True
        data["models"][0]["files"]["model"]["url"] = None
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.assertRuleViolation("model-catalog", "models/catalog.json")

    def test_model_catalog_rejects_bad_hash_and_license(self) -> None:
        path = self.root / "models/catalog.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"][0]["license"] = "CC-BY-NC-4.0"
        data["models"][0]["files"]["model"]["sha256"] = "short"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        out = self.assertRuleViolation("model-catalog", "models/catalog.json")
        self.assertIn("sha256", out)
        self.assertIn("license", out)

    def test_model_catalog_rejects_manifest_mismatch(self) -> None:
        write(
            self.root,
            "models/kokoro/siren.json",
            json.dumps(
                {
                    "id": "demo-en",
                    "family": "kokoro",
                    "license": "Apache-2.0",
                    "published": False,
                    "default_voice": "af_heart",
                    "files": {"model": {"path": "demo.gguf", "size": 9999, "sha256": "a" * 64}},
                }
            )
            + "\n",
        )
        path = self.root / "models/catalog.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"][0]["manifest"] = "models/kokoro/siren.json"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.assertRuleViolation("model-catalog", "models/catalog.json")

    def test_model_catalog_rejects_stale_generated_kotlin(self) -> None:
        write(
            self.root,
            "android-models/src/main/java/dev/azaeldrm/siren/GeneratedCatalog.kt",
            "// stale generated file\npackage dev.azaeldrm.siren\ninternal object GeneratedCatalog {}\n",
        )
        self.assertRuleViolation(
            "model-catalog",
            "android-models/src/main/java/dev/azaeldrm/siren/GeneratedCatalog.kt",
        )

    def test_model_catalog_rejects_unpinned_secondary_url_and_bad_file_license(self) -> None:
        path = self.root / "models/catalog.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"][0]["files"]["model"]["urls"] = [
            "https://huggingface.co/org/model/resolve/main/demo.gguf"
        ]
        data["models"][0]["files"]["model"]["license"] = "GPL-3.0"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        out = self.assertRuleViolation("model-catalog", "models/catalog.json")
        self.assertIn("floating ref", out)
        self.assertIn("forbidden license", out)

    def test_family_isolation_still_applies_to_android_models_code(self) -> None:
        write(
            self.root,
            "android-models/src/main/java/dev/azaeldrm/siren/BadHelper.kt",
            'val special = "kokoro"\n',
        )
        self.assertRuleViolation(
            "family-isolation",
            "android-models/src/main/java/dev/azaeldrm/siren/BadHelper.kt",
        )

    def test_model_catalog_rejects_url_pin_bypasses(self) -> None:
        bad_urls = [
            "https://huggingface.co:443/org/m/resolve/v1.0/demo.gguf",
            "https://huggingface.co./org/m/resolve/dev/demo.gguf",
            "https://huggingface.co/org/m/raw/dev/demo.gguf",
            "https://huggingface.co/org/m/resolve/0123456789abcdef0123456789abcdef01234567/../main/demo.gguf",
            "https://user:pass@example.com/demo.gguf",
            "https://127.0.0.1/demo.gguf",
        ]
        path = self.root / "models/catalog.json"
        orig = path.read_text(encoding="utf-8")
        for url in bad_urls:
            data = json.loads(orig)
            data["models"][0]["files"]["model"]["url"] = url
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            self.assertRuleViolation("model-catalog", "models/catalog.json")

    def test_model_catalog_enforces_strict_license_allowlist(self) -> None:
        path = self.root / "models/catalog.json"
        orig = path.read_text(encoding="utf-8")
        for bad_lic in ("CC_BY_NC_4.0", "All Rights Reserved", "SSPL-1.0"):
            data = json.loads(orig)
            data["models"][0]["license"] = bad_lic
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            out = self.assertRuleViolation("model-catalog", "models/catalog.json")
            self.assertIn("forbidden license", out)

    def test_model_catalog_rejects_extra_catalog_file_and_duplicate_paths(self) -> None:
        write(
            self.root,
            "models/kokoro/siren.json",
            json.dumps(
                {
                    "id": "demo-en",
                    "family": "kokoro",
                    "license": "Apache-2.0",
                    "published": False,
                    "default_voice": "af_heart",
                    "files": {"model": {"path": "demo.gguf", "size": 100, "sha256": "a" * 64}},
                }
            )
            + "\n",
        )
        path = self.root / "models/catalog.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"][0]["manifest"] = "models/kokoro/siren.json"
        data["models"][0]["files"]["dup"] = {
            "path": "demo.gguf",
            "size": 100,
            "sha256": "a" * 64,
            "url": None,
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        out = self.assertRuleViolation("model-catalog", "models/catalog.json")
        self.assertIn("duplicate file path", out)
        self.assertIn("missing from models/kokoro/siren.json", out)


if __name__ == "__main__":
    unittest.main()
