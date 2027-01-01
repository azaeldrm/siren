#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/lib/teacher_check.py (stage limits, trace reader, fault injection)."""

from __future__ import annotations

import copy
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))
import teacher_check as mod  # noqa: E402

SCRIPT_PATH = LIB_DIR / "teacher_check.py"


def _phonon_passing_sent() -> dict[str, dict[str, Any]]:
    return {
        "voice_proj": {"max_abs_err": 7.15e-7, "rmse": 5.35e-8, "cosine": 1.0},
        "prefill_layer_0": {"max_abs_err": 4.47e-8, "rmse": 9.60e-9, "cosine": 1.0},
        "prefill_layer_3": {"max_abs_err": 2.10e-3, "rmse": 6.75e-4, "cosine": 0.99996},
        "step0_layer_0": {"max_abs_err": 4.47e-8, "rmse": 1.07e-8, "cosine": 1.0},
        "step0_layer_3": {"max_abs_err": 2.37e-3, "rmse": 7.58e-4, "cosine": 0.99994},
        "backbone_h": {"max_abs_err": 6.53e-2, "rmse": 8.12e-3, "cosine": 0.999873},
        "eos_scores": {
            "max_abs_err": 9.94e-2,
            "rmse": 3.34e-2,
            "pc_eos_step": 47,
            "dev_eos_step": 47,
            "eos_step_match": True,
            "min_eos_margin": 5.17,
        },
        "flow_latents": {"max_abs_err": 1.46e-6, "rmse": 1.97e-7, "cosine": 1.0},
        "mimi_layer_0": {"max_abs_err": 1.13e-6, "rmse": 1.44e-7, "cosine": 1.0},
        "mimi_audio": {
            "max_abs_err": 2.44e-6,
            "rmse": 7.77e-8,
            "snr_db": 119.4,
            "cosine": 1.0,
        },
        "summary": {"family": "phonon", "n_steps_gen": 50, "n_frames_kept": 49, "sample_rate": 24000},
    }


def _soprano_passing_sent(
    flips: list[dict[str, Any]] | None = None,
    *,
    total: int = 100,
    flips_count: int | None = None,
) -> dict[str, dict[str, Any]]:
    flip_list = flips if flips is not None else [{"step": 14, "pc_margin": 1.04e-2, "dev_diff": 1.36e-2}]
    fc = flips_count if flips_count is not None else len(flip_list)
    return {
        "prefill_layer_0": {"max_abs_err": 3.81e-6, "rmse": 2.83e-7, "cosine": 1.0},
        "prefill_layer_8": {"max_abs_err": 5.67e-2, "rmse": 1.93e-2, "cosine": 0.99998},
        "prefill_layer_16": {"max_abs_err": 0.79, "rmse": 0.147, "cosine": 0.999937},
        "step0_layer_0": {"max_abs_err": 2.86e-6, "rmse": 2.12e-7, "cosine": 1.0},
        "step0_layer_8": {"max_abs_err": 7.48e-2, "rmse": 2.41e-2, "cosine": 0.99997},
        "step0_layer_16": {"max_abs_err": 0.56, "rmse": 0.153, "cosine": 0.999929},
        "step0_logits": {"max_abs_err": 9.65e-2, "rmse": 3.38e-2, "cosine": 0.999971},
        "lm_hidden": {"max_abs_err": 1.63e-1, "rmse": 1.48e-2, "cosine": 0.999890},
        "lm_teacher_forced": {
            "argmax_matches": total - fc,
            "total_steps": total,
            "flips_count": fc,
            "max_top1_val_err": 0.189,
            "min_pc_margin": 1.30e-3,
            "flips": flip_list,
        },
        "vocos_audio": {
            "max_abs_err": 5.67e-6,
            "rmse": 2.00e-7,
            "snr_db": 110.2,
            "cosine": 1.0,
        },
        "summary": {"family": "soprano", "total_steps": total, "n_hid": total - 1, "sample_rate": 32000},
    }


def _pack_i32_vec(vals: list[int]) -> bytes:
    return struct.pack(f"<Q{len(vals)}i", len(vals), *vals)


def _pack_f32_vec(vals: list[float]) -> bytes:
    return struct.pack(f"<Q{len(vals)}f", len(vals), *vals)


def _build_phonon_trace_bytes(
    *,
    seed: int = 42,
    n_steps_gen: int = 2,
    latent_dim: int = 2,
    prompt_tokens: list[int] | None = None,
    voice_emb: list[float] | None = None,
    flow_noise: list[float] | None = None,
    trailing: bytes = b"",
) -> bytes:
    pt = prompt_tokens if prompt_tokens is not None else [10, 20, 30]
    ve = voice_emb if voice_emb is not None else [0.1, -0.2, 0.3, 0.4]
    fn = flow_noise if flow_noise is not None else [0.25, -0.5, 1.0, -0.125]
    parts = [
        mod.TRACE_MAGIC,
        struct.pack("<II", mod.TRACE_VERSION, mod.FAMILY_TAG_PHONON),
        struct.pack(
            "<10IQffi",
            24000,
            6,
            1024,
            latent_dim,
            2,
            512,
            1,
            n_steps_gen,
            max(1, n_steps_gen - 1),
            2,
            seed,
            0.5477226,
            4.0,
            1,
        ),
        _pack_f32_vec(ve),
        _pack_i32_vec(pt),
        _pack_f32_vec([0.0]),  # prefill_layers
        _pack_f32_vec([0.0]),  # step0_layers
        _pack_f32_vec([0.0]),  # backbone_h
        _pack_f32_vec([0.0]),  # eos_scores
        _pack_f32_vec(fn),     # flow_noise
        _pack_f32_vec([0.0]),  # latents
        _pack_f32_vec([0.0]),  # mimi_layers
        _pack_f32_vec([0.0]),  # audio
        trailing,
    ]
    return b"".join(parts)


def _build_soprano_trace_bytes(
    *,
    stop_id: int = 3,
    prompt_tokens: list[int] | None = None,
    gen_tokens: list[int] | None = None,
    top1_id: list[int] | None = None,
    top1_val: list[float] | None = None,
    top2_id: list[int] | None = None,
    top2_val: list[float] | None = None,
    trailing: bytes = b"",
) -> bytes:
    pt = prompt_tokens if prompt_tokens is not None else [1, 2, 3, 4]
    gt = gen_tokens if gen_tokens is not None else [100, 200, 3]
    t1i = top1_id if top1_id is not None else [100, 200, 3]
    t1v = top1_val if top1_val is not None else [10.0, 9.5, 12.0]
    t2i = top2_id if top2_id is not None else [101, 201, 4]
    t2v = top2_val if top2_val is not None else [9.0, 9.49, 8.0]
    parts = [
        mod.TRACE_MAGIC,
        struct.pack("<II", mod.TRACE_VERSION, mod.FAMILY_TAG_SOPRANO),
        struct.pack("<IIIIiI", 32000, 17, 512, 8192, stop_id, 2),
        _pack_i32_vec(pt),
        _pack_i32_vec(gt),
        _pack_f32_vec([0.0]),  # prefill_layers
        _pack_f32_vec([0.0]),  # step0_layers
        _pack_i32_vec(t1i),
        _pack_f32_vec(t1v),
        _pack_i32_vec(t2i),
        _pack_f32_vec(t2v),
        _pack_f32_vec([0.0]),  # step0_logits
        _pack_f32_vec([0.0]),  # audio_hidden
        _pack_f32_vec([0.0]),  # audio
        trailing,
    ]
    return b"".join(parts)


class TeacherCheckTests(unittest.TestCase):
    def test_phonon_measured_phone_metrics_pass(self) -> None:
        res = mod.check_phonon_verify({0: _phonon_passing_sent(), 1: _phonon_passing_sent()})
        self.assertTrue(res["passed"], res["failures"])

    def test_soprano_measured_phone_metrics_pass(self) -> None:
        res = mod.check_soprano_verify({0: _soprano_passing_sent(), 1: _soprano_passing_sent([])})
        self.assertTrue(res["passed"], res["failures"])
        self.assertAlmostEqual(res["flip_rate"], 1.0 / 200.0)

    def test_bit_exact_null_snr_passes_while_nonzero_null_snr_fails(self) -> None:
        # Bit-exact self-verification emits `"snr_db": null` with `rmse == 0, max_abs_err == 0`.
        ph_exact = _phonon_passing_sent()
        ph_exact["mimi_audio"] = {"max_abs_err": 0.0, "rmse": 0.0, "snr_db": None, "cosine": 1.0}
        self.assertTrue(mod.check_phonon_verify({0: ph_exact})["passed"])

        so_exact = _soprano_passing_sent([])
        so_exact["vocos_audio"] = {"max_abs_err": 0.0, "rmse": 0.0, "snr_db": None, "cosine": 1.0}
        self.assertTrue(mod.check_soprano_verify({0: so_exact})["passed"])

        # Non-zero error with null snr_db (e.g. NaN serialized to null) must still FAIL.
        ph_bad = _phonon_passing_sent()
        ph_bad["mimi_audio"] = {"max_abs_err": 1e-5, "rmse": 1e-6, "snr_db": None, "cosine": 1.0}
        self.assertFalse(mod.check_phonon_verify({0: ph_bad})["passed"])

    def test_bare_cli_jsonl_parsed_without_sent_begin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jsonl = Path(td) / "bare.jsonl"
            lines: list[str] = []
            # Two concatenated bare `siren-cli teacher-check` runs with NO `sent_begin` marker.
            for _ in range(2):
                for stage, payload in _phonon_passing_sent().items():
                    lines.append(json.dumps({"teacher_check": True, "stage": stage, **payload}))
            jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            parsed = mod.parse_verify_jsonl(jsonl)
            self.assertEqual(sorted(parsed.keys()), [0, 1])
            res = mod.check_phonon_verify(parsed)
            self.assertTrue(res["passed"], res["failures"])
            self.assertEqual(res["sents"], 2)

    def test_phonon_fault_injection_caught(self) -> None:
        faults: list[tuple[str, str, Any]] = [
            ("voice_proj", "max_abs_err", 5e-4),
            ("prefill_layer_0", "rmse", 5e-5),
            ("prefill_layer_3", "rmse", 0.08),
            ("step0_layer_0", "max_abs_err", 5e-4),
            ("step0_layer_3", "cosine", 0.995),
            ("backbone_h", "rmse", 0.05),
            ("backbone_h", "cosine", 0.995),
            ("eos_scores", "eos_step_match", False),
            ("eos_scores", "min_eos_margin", None),
            ("flow_latents", "rmse", 1e-3),
            ("mimi_layer_0", "rmse", 5e-4),
            ("mimi_audio", "snr_db", 85.0),
            ("mimi_audio", "snr_db", float("nan")),
        ]
        for stage, field, bad_val in faults:
            sent = _phonon_passing_sent()
            sent[stage][field] = bad_val
            res = mod.check_phonon_verify({0: sent})
            self.assertFalse(res["passed"], f"expected FAIL for {stage}.{field}={bad_val}")

    def test_soprano_fault_injection_caught(self) -> None:
        faults: list[tuple[str, str, Any]] = [
            ("prefill_layer_0", "rmse", 1e-4),
            ("prefill_layer_8", "rmse", 0.50),
            ("step0_layer_0", "max_abs_err", 5e-4),
            ("step0_layer_8", "cosine", 0.990),
            ("prefill_layer_16", "rmse", 0.60),
            ("step0_layer_16", "cosine", 0.990),
            ("step0_logits", "rmse", 0.15),
            ("lm_hidden", "rmse", 0.10),
            ("lm_teacher_forced", "max_top1_val_err", 0.75),
            ("vocos_audio", "snr_db", 80.0),
            ("vocos_audio", "snr_db", float("inf")),
        ]
        for stage, field, bad_val in faults:
            sent = _soprano_passing_sent()
            sent[stage][field] = bad_val
            res = mod.check_soprano_verify({0: sent})
            self.assertFalse(res["passed"], f"expected FAIL for {stage}.{field}={bad_val}")

    def test_soprano_large_margin_flip_rate_and_20_flip_cap(self) -> None:
        # Single flip at a large PC logit margin (0.50) indicates a real kernel bug.
        large_margin = _soprano_passing_sent([{"step": 5, "pc_margin": 0.50, "dev_diff": 0.02}])
        res = mod.check_soprano_verify({0: large_margin})
        self.assertFalse(res["passed"])
        self.assertTrue(any("pc_margin" in f for f in res["failures"]))

        # Excessive flip rate (12/100 = 12% > 8%) even with small margins must fail.
        many_flips = [{"step": i, "pc_margin": 0.01, "dev_diff": 0.02} for i in range(12)]
        res_rate = mod.check_soprano_verify({0: _soprano_passing_sent(many_flips)})
        self.assertFalse(res_rate["passed"])
        self.assertTrue(any("flip_rate" in f for f in res_rate["failures"]))

        # Truncated flip list matching Rust's MAX_REPORTED_FLIPS=20 on a long sentence (22/400 = 5.5%) passes.
        capped_flips = [{"step": i, "pc_margin": 0.01, "dev_diff": 0.02} for i in range(20)]
        res_cap = mod.check_soprano_verify(
            {0: _soprano_passing_sent(capped_flips, total=400, flips_count=22)}
        )
        self.assertTrue(res_cap["passed"], res_cap["failures"])

    def test_single_step_trace_optional_step0_allowed(self) -> None:
        ph = _phonon_passing_sent()
        ph["summary"]["n_steps_gen"] = 1
        del ph["step0_layer_0"]
        del ph["step0_layer_3"]
        self.assertTrue(mod.check_phonon_verify({0: ph})["passed"])

    def test_missing_stage_rejected(self) -> None:
        ph = _phonon_passing_sent()
        del ph["flow_latents"]
        self.assertFalse(mod.check_phonon_verify({0: ph})["passed"])

        so = _soprano_passing_sent()
        del so["vocos_audio"]
        self.assertFalse(mod.check_soprano_verify({0: so})["passed"])

    def test_fp32_parity_ratio(self) -> None:
        ok, ratio = mod.check_fp32_parity_ratio(0.0155, 0.0150)
        self.assertTrue(ok)
        self.assertAlmostEqual(ratio, 0.0155 / 0.0150)

        bad, ratio_bad = mod.check_fp32_parity_ratio(0.030, 0.015)
        self.assertFalse(bad)
        self.assertAlmostEqual(ratio_bad, 2.0)

    def test_binary_trace_roundtrip_and_strict_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_pc = d / "pc_phonon_s0.trace"
            p_dev = d / "phone_phonon_s0.trace"
            p_pc.write_bytes(_build_phonon_trace_bytes())
            p_dev.write_bytes(_build_phonon_trace_bytes(voice_emb=[0.1 + 1e-7, -0.2, 0.3, 0.4]))

            ta = mod.read_phonon_trace(p_pc)
            tb = mod.read_phonon_trace(p_dev)
            pair = mod.check_trace_pair_phonon(ta, tb)
            self.assertTrue(pair["passed"], pair["failures"])
            self.assertEqual(pair["flow_noise_max_diff"], 0.0)

            # Noise mismatch must fail.
            p_bad_noise = d / "bad_noise.trace"
            p_bad_noise.write_bytes(_build_phonon_trace_bytes(flow_noise=[0.25 + 1e-5, -0.5, 1.0, -0.125]))
            pair_bad = mod.check_trace_pair_phonon(ta, mod.read_phonon_trace(p_bad_noise))
            self.assertFalse(pair_bad["passed"])

            # Structural flow_noise length mismatch must raise TraceFormatError.
            p_short_noise = d / "short_noise.trace"
            p_short_noise.write_bytes(_build_phonon_trace_bytes(flow_noise=[0.25, -0.5]))
            with self.assertRaises(mod.TraceFormatError):
                mod.read_phonon_trace(p_short_noise)

            # Trailing bytes must raise TraceFormatError (guards against layout drift).
            p_trail = d / "trailing.trace"
            p_trail.write_bytes(_build_phonon_trace_bytes(trailing=b"\x00\x01"))
            with self.assertRaises(mod.TraceFormatError):
                mod.read_phonon_trace(p_trail)

            # Soprano malformed top1 vector length must raise TraceFormatError (never IndexError).
            s_malformed = d / "s_malformed.trace"
            s_malformed.write_bytes(_build_soprano_trace_bytes(top1_id=[100]))
            with self.assertRaises(mod.TraceFormatError):
                mod.read_soprano_trace(s_malformed)

            # Soprano swapped top1/top2 detection.
            s_pc = d / "pc_soprano_s0.trace"
            s_dev = d / "phone_soprano_s0.trace"
            s_pc.write_bytes(_build_soprano_trace_bytes())
            s_dev.write_bytes(
                _build_soprano_trace_bytes(
                    gen_tokens=[100, 201, 3],
                    top1_id=[100, 201, 3],
                    top1_val=[10.0, 9.52, 12.0],
                    top2_id=[101, 200, 4],
                    top2_val=[9.0, 9.48, 8.0],
                )
            )
            spair = mod.check_trace_pair_soprano(
                mod.read_soprano_trace(s_pc),
                mod.read_soprano_trace(s_dev),
            )
            self.assertTrue(spair["passed"], spair["failures"])
            self.assertIsNotNone(spair["first_diff"])
            assert spair["first_diff"] is not None
            self.assertEqual(spair["first_diff"]["step"], 1)
            self.assertTrue(spair["first_diff"]["top1_swapped"])
            self.assertAlmostEqual(spair["first_diff"]["pc_gap"], 0.01, places=5)

    def test_cli_pass_and_fail_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            jsonl = d / "verify.jsonl"
            out_json = d / "report.json"

            def _write_bare_jsonl(sent_data: dict[str, dict[str, Any]]) -> None:
                lines = [
                    json.dumps({"teacher_check": True, "stage": stage, **payload})
                    for stage, payload in sent_data.items()
                ]
                jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            _write_bare_jsonl(_phonon_passing_sent())
            pc_dir = d / "pc"
            dev_dir = d / "dev"
            pc_dir.mkdir()
            dev_dir.mkdir()
            (pc_dir / "pc_phonon_s0.trace").write_bytes(_build_phonon_trace_bytes())
            (dev_dir / "phone_phonon_s0.trace").write_bytes(_build_phonon_trace_bytes())

            ok = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--family",
                    "phonon",
                    "--verify-jsonl",
                    str(jsonl),
                    "--pc-trace-dir",
                    str(pc_dir),
                    "--dev-trace-dir",
                    str(dev_dir),
                    "--sents",
                    "1",
                    "--json-out",
                    str(out_json),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])

            # Inject a prefill_layer_0 kernel fault and verify CLI returns 1.
            bad = copy.deepcopy(_phonon_passing_sent())
            bad["prefill_layer_0"]["rmse"] = 5e-5
            _write_bare_jsonl(bad)
            fail = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--family",
                    "phonon",
                    "--verify-jsonl",
                    str(jsonl),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(fail.returncode, 1, fail.stdout + fail.stderr)


if __name__ == "__main__":
    unittest.main()
