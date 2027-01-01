#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/lib/sound_check.py using synthetic PCM16 WAV fixtures."""

from __future__ import annotations

import array
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))
import sound_check as mod  # noqa: E402

SCRIPT_PATH = LIB_DIR / "sound_check.py"
SR = 24000


def _synth_speech_like(duration_s: float = 3.0, sr: int = SR, freq_shift: float = 1.0) -> list[int]:
    """Generate a deterministic multi-harmonic amplitude-modulated waveform."""
    n = round(duration_s * sr)
    out: list[int] = [0] * n
    harmonics = (
        (165.0 * freq_shift, 0.30, 0.0),
        (330.0 * freq_shift, 0.22, 0.7),
        (510.0 * freq_shift, 0.16, 1.4),
        (980.0 * freq_shift, 0.10, 2.1),
        (1720.0 * freq_shift, 0.06, 0.3),
    )
    two_pi = 2.0 * math.pi
    rng = random.Random(7)
    for i in range(n):
        t = i / sr
        # Syllable-like envelope staying well above silence threshold.
        env = 0.45 + 0.35 * math.sin(two_pi * 3.1 * t) + 0.15 * math.sin(two_pi * 7.3 * t)
        val = 0.0
        for freq, amp, phase in harmonics:
            val += amp * math.sin(two_pi * freq * t + phase)
        # Subtle deterministic broadband aspiration component like voiced speech.
        val += rng.uniform(-0.025, 0.025)
        s = round(max(-1.0, min(1.0, val * env * 0.65)) * 32767.0)
        out[i] = max(-32768, min(32767, s))
    return out


def _write_wav(path: Path, samples: list[int], *, sr: int = SR, channels: int = 1, sampwidth: int = 2) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        if sampwidth == 2:
            arr = array.array("h", samples)
            if sys.byteorder != "little":
                arr.byteswap()
            wf.writeframes(arr.tobytes())
        else:
            raw = bytes(len(samples) * channels * sampwidth)
            wf.writeframes(raw)
    return path


def _synth_tier2_speech_like(
    duration_s: float = 3.0,
    sr: int = SR,
    *,
    with_plosive: bool = False,
) -> list[int]:
    """Generate a speech-like waveform with quiet pauses (~-23 dBFS RMS, low floor)."""
    n = round(duration_s * sr)
    out: list[int] = [0] * n
    harmonics = (
        (165.0, 0.32, 0.0),
        (330.0, 0.24, 0.7),
        (510.0, 0.16, 1.4),
        (980.0, 0.10, 2.1),
        (1720.0, 0.06, 0.3),
    )
    two_pi = 2.0 * math.pi
    rng = random.Random(19)
    # 0.25 s voiced / 0.15 s quiet cycle gives >20% quiet frames (p10 <= -40 dB)
    # while keeping internal silence gaps well below 1.0 s.
    cycle = 0.40
    voiced = 0.26
    fade = 0.02
    for i in range(n):
        t = i / sr
        phase_t = t % cycle
        if phase_t < fade:
            gate = phase_t / fade
        elif phase_t < voiced - fade:
            gate = 1.0
        elif phase_t < voiced:
            gate = (voiced - phase_t) / fade
        else:
            gate = 0.0
        if gate > 0.0:
            val = 0.0
            for freq, amp, phase in harmonics:
                val += amp * math.sin(two_pi * freq * t + phase)
            val += rng.uniform(-0.02, 0.02)
            # ~0.35 peak amplitude yields ~-22 dBFS overall RMS.
            s = round(max(-1.0, min(1.0, val * gate * 0.35)) * 32767.0)
            out[i] = max(-32768, min(32767, s))
        else:
            # Very quiet background (~-78 dBFS) like clean neural TTS silence.
            out[i] = rng.randint(-4, 4)

    if with_plosive and n > sr:
        # Inject a natural 12 ms plosive burst with sustained high-frequency energy
        # (max_d2 > 0.30, yet elevated across +/-10 ms so click_count remains 0).
        burst_start = round(sr * 0.5)
        burst_len = round(sr * 0.012)
        for j in range(burst_len):
            idx = burst_start + j
            if idx >= n:
                break
            env = math.sin(math.pi * j / burst_len)
            burst_val = (0.14 if j % 2 == 0 else -0.14) * env + rng.uniform(-0.04, 0.04) * env
            s = out[idx] + round(burst_val * 32767.0)
            out[idx] = max(-32767, min(32767, s))

    return out


class SoundCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.base_samples = _synth_speech_like(duration_s=3.0, sr=SR)
        self.ref_wav = _write_wav(self.tmp / "ref.wav", self.base_samples)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_audio_passes(self) -> None:
        self_res = mod.evaluate_audio(self.ref_wav, ref_path=self.ref_wav, min_corr=0.999)
        self.assertTrue(self_res["passed"], self_res)
        self.assertGreater(self_res["metrics"]["pearson_corr"], 0.9999)
        self.assertLess(self_res["metrics"]["avg_spec_diff_db"], 0.001)

        rng = random.Random(42)
        noisy = [
            max(-32768, min(32767, s + rng.randint(-6, 6))) for s in self.base_samples
        ]
        noisy_wav = _write_wav(self.tmp / "noisy.wav", noisy)
        noisy_res = mod.evaluate_audio(noisy_wav, ref_path=self.ref_wav, min_corr=0.999)
        self.assertTrue(noisy_res["passed"], noisy_res)
        self.assertGreater(noisy_res["metrics"]["pearson_corr"], 0.999)
        self.assertLess(noisy_res["metrics"]["avg_spec_diff_db"], 0.2)

    def test_silent_audio_fails(self) -> None:
        zero_wav = _write_wav(self.tmp / "zero.wav", [0] * (SR * 2))
        res_zero = mod.evaluate_audio(zero_wav)
        self.assertFalse(res_zero["passed"])
        self.assertIn("min_rms", res_zero["failed_checks"])

        near_zero = _write_wav(self.tmp / "near_zero.wav", [10 if i % 2 == 0 else -10 for i in range(SR * 2)])
        res_near = mod.evaluate_audio(near_zero)
        self.assertFalse(res_near["passed"])
        self.assertIn("min_rms", res_near["failed_checks"])

    def test_clipped_audio_fails(self) -> None:
        clipped = [max(-32767, min(32767, s * 5)) for s in self.base_samples]
        clip_wav = _write_wav(self.tmp / "clipped.wav", clipped)
        res = mod.evaluate_audio(clip_wav)
        self.assertFalse(res["passed"])
        self.assertIn("clipping", res["failed_checks"])

        # Also fail on > 3 consecutive full-scale samples even if ratio is tiny.
        burst = list(self.base_samples)
        for i in range(1000, 1005):
            burst[i] = 32767
        burst_wav = _write_wav(self.tmp / "burst.wav", burst)
        res_burst = mod.evaluate_audio(burst_wav, max_clip_ratio=0.1)
        self.assertFalse(res_burst["passed"])
        self.assertIn("clipping", res_burst["failed_checks"])

    def test_short_audio_fails(self) -> None:
        half_wav = _write_wav(self.tmp / "half.wav", self.base_samples[: len(self.base_samples) // 2])
        res = mod.evaluate_audio(half_wav, ref_path=self.ref_wav)
        self.assertFalse(res["passed"])
        self.assertIn("length", res["failed_checks"])

    def test_swapped_audio_fails(self) -> None:
        mid = len(self.base_samples) // 2
        swapped = self.base_samples[mid:] + self.base_samples[:mid]
        swapped_wav = _write_wav(self.tmp / "swapped.wav", swapped)
        res_swap = mod.evaluate_audio(swapped_wav, ref_path=self.ref_wav, min_corr=0.9)
        self.assertFalse(res_swap["passed"])
        self.assertIn("spec_db", res_swap["failed_checks"])
        self.assertIn("min_corr", res_swap["failed_checks"])

        shifted_wav = _write_wav(
            self.tmp / "shifted.wav",
            _synth_speech_like(duration_s=3.0, sr=SR, freq_shift=1.47),
        )
        res_shift = mod.evaluate_audio(shifted_wav, ref_path=self.ref_wav, min_corr=0.5)
        self.assertFalse(res_shift["passed"])
        self.assertIn("spec_db", res_shift["failed_checks"])
        self.assertIn("min_corr", res_shift["failed_checks"])

    def test_internal_silence_gap_fails(self) -> None:
        part = self.base_samples[:SR]
        gap = [0] * round(SR * 1.3)
        gapped_wav = _write_wav(self.tmp / "gap.wav", part + gap + part)
        res = mod.evaluate_audio(gapped_wav)
        self.assertFalse(res["passed"])
        self.assertIn("internal_silence", res["failed_checks"])
        self.assertGreaterEqual(res["metrics"]["max_internal_silence_s"], 1.25)

    def test_format_validation_fails(self) -> None:
        wrong_sr = _write_wav(self.tmp / "sr16k.wav", self.base_samples[:16000], sr=16000)
        res_sr = mod.evaluate_audio(wrong_sr, expected_sr=24000)
        self.assertFalse(res_sr["passed"])
        self.assertIn("wav_format", res_sr["failed_checks"])

        stereo = _write_wav(self.tmp / "stereo.wav", [0] * (SR * 2), sr=SR, channels=2)
        res_ch = mod.evaluate_audio(stereo, expected_sr=SR)
        self.assertFalse(res_ch["passed"])
        self.assertIn("wav_format", res_ch["failed_checks"])

    def test_cli_exit_codes(self) -> None:
        json_out = self.tmp / "report.json"
        pass_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                str(self.ref_wav),
                "--ref",
                str(self.ref_wav),
                "--min-corr",
                "0.99",
                "--json-out",
                str(json_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(pass_proc.returncode, 0, pass_proc.stderr + pass_proc.stdout)
        parsed = json.loads(pass_proc.stdout)
        self.assertTrue(parsed["passed"])
        self.assertEqual(json.loads(json_out.read_text(encoding="utf-8")), parsed)

        silent_wav = _write_wav(self.tmp / "cli_silent.wav", [0] * SR)
        fail_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(silent_wav)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(fail_proc.returncode, 1, fail_proc.stderr + fail_proc.stdout)
        self.assertFalse(json.loads(fail_proc.stdout)["passed"])

        missing_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(self.tmp / "does_not_exist.wav")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(missing_proc.returncode, 2)

    def test_spec_corr_and_exact_length(self) -> None:
        # Identical WAV: spec_corr == 1.0, exact sample match passes.
        id_res = mod.evaluate_audio(
            self.ref_wav,
            ref_path=self.ref_wav,
            min_spec_corr=0.95,
            max_length_diff_s=0.0,
        )
        self.assertTrue(id_res["passed"], id_res)
        self.assertEqual(id_res["metrics"]["spec_corr"], 1.0)
        self.assertIn("spec_corr", id_res["checks"])
        self.assertTrue(id_res["checks"]["spec_corr"]["passed"])

        # Spectrally distorted/shifted WAV with matched length and RMS fails spec_corr.
        shifted_raw = _synth_speech_like(duration_s=3.0, sr=SR, freq_shift=1.47)
        ref_rms = math.sqrt(sum(s * s for s in self.base_samples) / len(self.base_samples))
        sh_rms = math.sqrt(sum(s * s for s in shifted_raw) / len(shifted_raw))
        scale = ref_rms / sh_rms
        shifted_matched = [max(-32767, min(32767, round(s * scale))) for s in shifted_raw]
        shifted_wav = _write_wav(self.tmp / "shifted_rms.wav", shifted_matched)
        dist_res = mod.evaluate_audio(
            shifted_wav,
            ref_path=self.ref_wav,
            min_spec_corr=0.95,
        )
        self.assertFalse(dist_res["passed"])
        self.assertIn("spec_corr", dist_res["failed_checks"])
        self.assertLess(dist_res["metrics"]["spec_corr"], 0.95)

        # 1-sample length mismatch fails --max-length-diff-s 0.0 (both --ref and --expected-samples).
        off_by_one_wav = _write_wav(self.tmp / "off_by_one.wav", self.base_samples[:-1])
        len_ref_res = mod.evaluate_audio(
            off_by_one_wav,
            ref_path=self.ref_wav,
            max_length_diff_s=0.0,
            min_spec_corr=0.95,
        )
        self.assertFalse(len_ref_res["passed"])
        self.assertIn("length", len_ref_res["failed_checks"])

        len_exp_res = mod.evaluate_audio(
            off_by_one_wav,
            expected_samples=len(self.base_samples),
            max_length_diff_s=0.0,
        )
        self.assertFalse(len_exp_res["passed"])
        self.assertIn("length", len_exp_res["failed_checks"])

    def test_tier1_pass_and_failures(self) -> None:
        # Missing --ref exits 2 in CLI.
        no_ref_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(self.ref_wav), "--tier", "tier1"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(no_ref_proc.returncode, 2)

        # Near-identical ref passes tier1.
        rng = random.Random(101)
        near = [max(-32767, min(32767, s + rng.randint(-2, 2))) for s in self.base_samples]
        near_wav = _write_wav(self.tmp / "t1_near.wav", near)
        pass_res = mod.evaluate_audio(near_wav, tier="tier1", ref_path=self.ref_wav)
        self.assertTrue(pass_res["passed"], pass_res)
        self.assertEqual(pass_res["metrics"]["click_count"], 0)
        self.assertEqual(pass_res["metrics"]["clipped_samples"], 0)
        self.assertEqual(pass_res["metrics"]["length_diff_s"], 0.0)
        for key in (
            "overall_rms_db",
            "active_rms_db",
            "peak_db",
            "floor_10th_db",
            "active_90th_db",
            "snr_db",
            "click_count",
            "max_d2",
            "max_click_ratio_p90",
            "abs_rms_diff_db",
            "dur_ratio",
        ):
            self.assertIn(key, pass_res["metrics"])

        # Spectral drift (> 0.5 dB) fails tier1.
        drifted = _synth_speech_like(duration_s=3.0, sr=SR, freq_shift=1.08)
        drift_wav = _write_wav(self.tmp / "t1_drift.wav", drifted)
        drift_res = mod.evaluate_audio(drift_wav, tier="tier1", ref_path=self.ref_wav)
        self.assertFalse(drift_res["passed"])
        self.assertGreater(drift_res["metrics"]["avg_spec_diff_db"], 0.5)
        self.assertIn("spec_db", drift_res["failed_checks"])

        # Non-zero sample length diff fails tier1.
        off_len_wav = _write_wav(self.tmp / "t1_len.wav", self.base_samples[:-1])
        len_res = mod.evaluate_audio(off_len_wav, tier="tier1", ref_path=self.ref_wav)
        self.assertFalse(len_res["passed"])
        self.assertIn("length", len_res["failed_checks"])

        # Single clipped sample fails tier1.
        one_clip = list(self.base_samples)
        one_clip[SR // 2] = 32767
        one_clip_wav = _write_wav(self.tmp / "t1_clip.wav", one_clip)
        clip_res = mod.evaluate_audio(one_clip_wav, tier="tier1", ref_path=self.ref_wav)
        self.assertFalse(clip_res["passed"])
        self.assertIn("clipping", clip_res["failed_checks"])

        # Single impulse click fails tier1.
        one_click = list(self.base_samples)
        one_click[SR] = round(0.85 * 32767)
        one_click_wav = _write_wav(self.tmp / "t1_click.wav", one_click)
        click_res = mod.evaluate_audio(one_click_wav, tier="tier1", ref_path=self.ref_wav)
        self.assertFalse(click_res["passed"])
        self.assertIn("clicks", click_res["failed_checks"])
        self.assertGreaterEqual(click_res["metrics"]["click_count"], 1)

    def test_tier2_pass_with_gaps_plosive_and_timeshift(self) -> None:
        clean_samples = _synth_tier2_speech_like(duration_s=3.0, sr=SR, with_plosive=True)
        clean_wav = _write_wav(self.tmp / "t2_clean.wav", clean_samples)
        text = "Please close the blue door and pack the charger."
        res = mod.evaluate_audio(clean_wav, tier="tier2", text=text, wer=0.0)
        self.assertTrue(res["passed"], res)
        self.assertGreater(res["metrics"]["max_d2"], 0.30)
        self.assertEqual(res["metrics"]["click_count"], 0)
        self.assertLessEqual(res["metrics"]["floor_10th_db"], -40.0)
        self.assertGreaterEqual(res["metrics"]["snr_db"], 20.0)

        # 100 ms autoregressive time-shift causes high spectral MAE, yet tier2 passes.
        shift_n = round(0.100 * SR)
        shifted_samples = [0] * shift_n + clean_samples
        shifted_wav = _write_wav(self.tmp / "t2_shifted.wav", shifted_samples)
        shift_res = mod.evaluate_audio(
            shifted_wav,
            tier="tier2",
            ref_path=clean_wav,
            text=text,
            wer=0.0,
        )
        self.assertTrue(shift_res["passed"], shift_res)
        self.assertGreater(shift_res["metrics"]["avg_spec_diff_db"], 1.5)
        self.assertGreater(abs(shift_res["metrics"]["length_diff_s"]), 0.05)
        self.assertNotIn("spec_db", shift_res["failed_checks"])
        self.assertNotIn("length", shift_res["failed_checks"])

    def test_tier2_negative_cases(self) -> None:
        clean = _synth_tier2_speech_like(duration_s=3.0, sr=SR)
        clean_wav = _write_wav(self.tmp / "t2_base.wav", clean)
        n = len(clean)
        rng = random.Random(42)

        # 1. Silence (-45 dB attenuation).
        gain_sil = 10.0 ** (-45.0 / 20.0)
        sil_wav = _write_wav(self.tmp / "t2_sil.wav", [round(s * gain_sil) for s in clean])
        res_sil = mod.evaluate_audio(sil_wav, tier="tier2", ref_path=clean_wav)
        self.assertFalse(res_sil["passed"])
        self.assertIn("loudness_overall", res_sil["failed_checks"])
        self.assertIn("loudness_active", res_sil["failed_checks"])
        self.assertIn("ref_rms_diff", res_sil["failed_checks"])

        # 2. Hard clipping (~2% of samples).
        mags = sorted(abs(s) for s in clean)
        p98 = mags[int(0.98 * (n - 1))]
        gain_clip = 32767.0 / max(p98, 1)
        clipped = [max(-32767, min(32767, round(s * gain_clip))) for s in clean]
        clip_wav = _write_wav(self.tmp / "t2_clip.wav", clipped)
        res_clip = mod.evaluate_audio(clip_wav, tier="tier2")
        self.assertFalse(res_clip["passed"])
        self.assertIn("clipping", res_clip["failed_checks"])

        # 3. Isolated impulse clicks (+0.8).
        clicked = list(clean)
        for pos in (int(n * 0.25), int(n * 0.50), int(n * 0.75)):
            clicked[pos] = round(0.80 * 32767)
        click_wav = _write_wav(self.tmp / "t2_click.wav", clicked)
        res_click = mod.evaluate_audio(click_wav, tier="tier2")
        self.assertFalse(res_click["passed"])
        self.assertIn("clicks", res_click["failed_checks"])
        self.assertGreaterEqual(res_click["metrics"]["click_count"], 1)

        # 4. DC chunk-join step (+0.45 with 100 ms linear decay).
        stepped = list(clean)
        decay_len = round(0.100 * SR)
        for pos in (int(n * 0.25), int(n * 0.65)):
            for k in range(decay_len):
                idx = pos + k
                if idx >= n:
                    break
                off = round(0.45 * (1.0 - k / decay_len) * 32767)
                stepped[idx] = max(-32767, min(32767, stepped[idx] + off))
        step_wav = _write_wav(self.tmp / "t2_step.wav", stepped)
        res_step = mod.evaluate_audio(step_wav, tier="tier2")
        self.assertFalse(res_step["passed"])
        self.assertIn("clicks", res_step["failed_checks"])
        self.assertGreaterEqual(res_step["metrics"]["click_count"], 1)

        # 5. -35 dBFS white noise floor.
        sigma = 10.0 ** (-35.0 / 20.0) * 32767.0
        noisy = [max(-32767, min(32767, round(s + rng.gauss(0.0, sigma)))) for s in clean]
        noise_wav = _write_wav(self.tmp / "t2_noise.wav", noisy)
        res_noise = mod.evaluate_audio(noise_wav, tier="tier2")
        self.assertFalse(res_noise["passed"])
        self.assertIn("noise_floor", res_noise["failed_checks"])
        self.assertIn("snr", res_noise["failed_checks"])

        # 6. Bad speaking rate (too fast and too slow).
        res_fast = mod.evaluate_audio(clean_wav, tier="tier2", text="a" * 120)
        self.assertFalse(res_fast["passed"])
        self.assertIn("speaking_rate", res_fast["failed_checks"])

        res_slow = mod.evaluate_audio(clean_wav, tier="tier2", text="short")
        self.assertFalse(res_slow["passed"])
        self.assertIn("speaking_rate", res_slow["failed_checks"])

        # 7. Truncated dur_ratio < 0.85.
        trunc_wav = _write_wav(self.tmp / "t2_trunc.wav", clean[: int(n * 0.45)])
        res_trunc = mod.evaluate_audio(trunc_wav, tier="tier2", ref_path=clean_wav)
        self.assertFalse(res_trunc["passed"])
        self.assertIn("dur_ratio", res_trunc["failed_checks"])

        # 8. Bad clip_wer > 0.25.
        res_wer = mod.evaluate_audio(clean_wav, tier="tier2", wer=0.30)
        self.assertFalse(res_wer["passed"])
        self.assertIn("clip_wer", res_wer["failed_checks"])

    def test_evaluate_corpus_tier2(self) -> None:
        ok_clip = {"passed": True, "metrics": {"click_count": 0}}
        click_clip = {"passed": True, "metrics": {"click_count": 1}}
        fail_clip = {"passed": False, "metrics": {"click_count": 0}}

        pass_corp = mod.evaluate_corpus_tier2([ok_clip, ok_clip], total_edits=5, total_ref_words=100)
        self.assertTrue(pass_corp["passed"], pass_corp)
        self.assertEqual(pass_corp["metrics"]["aggregate_wer"], 0.05)

        fail_wer = mod.evaluate_corpus_tier2([ok_clip, ok_clip], total_edits=6, total_ref_words=100)
        self.assertFalse(fail_wer["passed"])
        self.assertIn("aggregate_wer", fail_wer["failed_checks"])

        fail_click = mod.evaluate_corpus_tier2([ok_clip, click_clip], total_edits=0, total_ref_words=100)
        self.assertFalse(fail_click["passed"])
        self.assertIn("mean_click_rate", fail_click["failed_checks"])

        fail_one = mod.evaluate_corpus_tier2([ok_clip, fail_clip])
        self.assertFalse(fail_one["passed"])
        self.assertIn("all_clips_passed", fail_one["failed_checks"])

    def test_text_privacy_not_emitted(self) -> None:
        clean_wav = _write_wav(self.tmp / "t2_priv.wav", _synth_tier2_speech_like(duration_s=3.0, sr=SR))
        secret = "secret phrase zeta nine"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                str(clean_wav),
                "--tier",
                "tier2",
                "--text",
                secret,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertNotIn(secret, proc.stdout)
        self.assertNotIn("secret phrase", proc.stdout)
        self.assertNotIn(secret, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["metrics"]["chars"], len(secret))
        self.assertIn("chars_per_sec", parsed["metrics"])

        # Also verify --text-file never leaks contents.
        secret_file = self.tmp / "secret.txt"
        secret_file.write_text(secret + "\n", encoding="utf-8")
        proc_file = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                str(clean_wav),
                "--tier",
                "tier2",
                "--text-file",
                str(secret_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_file.returncode, 0, proc_file.stderr + proc_file.stdout)
        self.assertNotIn(secret, proc_file.stdout)
        self.assertNotIn(secret, proc_file.stderr)


if __name__ == "__main__":
    unittest.main()
