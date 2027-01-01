#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Automatic audio quality and reference-comparison checker for siren (pure stdlib).

Supports three evaluation tiers via --tier:
  - default (backwards compatible):
      1. Valid mono PCM16 WAV format, sample rate, and non-empty length.
      2. Minimum RMS level (rejects silence).
      3. Clipping ratio and consecutive full-scale sample runs.
      4. Longest contiguous internal silence gap inside active speech (20 ms frames).
      5. Duration minimum and optional expected-sample / reference length tolerance.
      6. Average 64-band log-mel STFT spectrum difference in dB and log-mel Pearson
         correlation (spec_corr) against --ref (Hann, n_fft=512, hop=256); also reports
         linear STFT bin-by-bin MAE in dB.
      7. Waveform Pearson correlation against --ref (enforced when --min-corr is set).
  - tier1 (teacher-forced strict spectral gate):
      Requires --ref. Defaults to avg_spec_diff_db <= 0.5, spec_corr >= 0.998,
      length_diff_s == 0.0, clip_ratio == 0.0, click_count == 0, and min_rms.
  - tier2 (free-running perceptual & health gate):
      Enforces loudness, clipping, noise floor, SNR, DC-immune click count, internal
      silence, duration ratio & RMS diff (when --ref is given), speaking rate (when
      --text/--text-file is given, without ever emitting text), and clip WER (when
      --wer is given). Spectral/length diffs are still reported as diagnostics.

Always computes and reports acoustic health metrics (overall_rms_db, active_rms_db,
peak_db, floor_10th_db, active_90th_db, snr_db, click_count, max_d2,
max_click_ratio_p90).

Prints one JSON summary to stdout (and optional --json-out).
Exit codes: 0 = PASS, 1 = FAIL, 2 = bad arguments or unreadable/malformed input.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any

# Pure-Python constants.
STFT_N_FFT = 512
STFT_HOP = 256
STFT_MAX_FRAMES = 800
SILENCE_FRAME_MS = 20.0
SILENCE_FRAME_RMS = 0.003
SPEC_ACTIVE_DB = -60.0
SPEC_LOG_EPS = 1e-6
SPEC_POWER_EPS = 1e-10
MEL_BANDS = 64
MEL_FMIN_HZ = 80.0
MEL_FMAX_HZ = 11025.0
CLIP_LEVEL = 32767
MAX_CONSECUTIVE_CLIP = 3
PCM16_SCALE = 1.0 / 32768.0
DB_EPS = 1e-12
FRAME_FLOOR_DB = -100.0
CLICK_D2_MIN = 0.30
CLICK_RMS_FLOOR = 0.005
CLICK_NB_P90_FLOOR = 0.002
CLICK_RATIO_RMS_MIN = 6.0
CLICK_RATIO_P90_MIN = 6.0
CLICK_WINDOW_MS = 10.0

VALID_TIERS = ("default", "tier1", "tier2")

TIER1_DEFAULTS: dict[str, Any] = {
    "max_spec_db": 0.5,
    "min_spec_corr": 0.998,
    "max_length_diff_s": 0.0,
    "max_clip_ratio": 0.0,
    "max_click_count": 0,
}

TIER2_THRESHOLDS: dict[str, Any] = {
    "min_overall_rms_db": -34.0,
    "max_overall_rms_db": -16.0,
    "min_active_rms_db": -32.0,
    "max_clip_ratio": 0.001,
    "max_consecutive_clipped": 3,
    "max_floor_10th_db": -40.0,
    "min_snr_db": 20.0,
    "max_click_count": 0,
    "max_internal_silence_s": 1.0,
    "min_chars_per_sec": 7.0,
    "max_chars_per_sec": 26.0,
    "max_clip_wer": 0.25,
    "dur_ratio_min": 0.85,
    "dur_ratio_max": 1.15,
    "max_abs_rms_diff_db": 3.0,
    "corpus_max_wer": 0.05,
    "corpus_max_mean_click_rate": 0.0,
}


def _build_fft_tables(n: int) -> tuple[list[int], list[list[float]], list[list[float]], list[float]]:
    """Precompute bit-reversal indices, per-stage twiddle factors, and Hann window."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FFT size must be a power of 2, got {n}")
    bits = n.bit_length() - 1
    bitrev = [0] * n
    for i in range(n):
        j = 0
        x = i
        for _ in range(bits):
            j = (j << 1) | (x & 1)
            x >>= 1
        bitrev[i] = j

    cos_stages: list[list[float]] = []
    sin_stages: list[list[float]] = []
    length = 2
    while length <= n:
        half = length >> 1
        step = -2.0 * math.pi / length
        cos_stages.append([math.cos(step * k) for k in range(half)])
        sin_stages.append([math.sin(step * k) for k in range(half)])
        length <<= 1

    if n > 1:
        hann = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)) for i in range(n)]
    else:
        hann = [1.0]
    return bitrev, cos_stages, sin_stages, hann


_FFT_512_TABLES = _build_fft_tables(STFT_N_FFT)


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = MEL_BANDS,
    fmin: float = MEL_FMIN_HZ,
    fmax: float | None = None,
) -> list[list[tuple[int, float]]]:
    """Build sparse triangular mel filterbank weights indexed by linear FFT bin."""
    if fmax is None:
        fmax = min(sr / 2.0, MEL_FMAX_HZ)
    m_min = _hz_to_mel(fmin)
    m_max = _hz_to_mel(fmax)
    pts = [
        _mel_to_hz(m_min + (m_max - m_min) * i / (n_mels + 1))
        for i in range(n_mels + 2)
    ]
    n_bins = n_fft // 2 + 1
    bins = [math.floor((n_fft + 1) * hz / sr) for hz in pts]
    bank: list[list[tuple[int, float]]] = []
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        weights: list[tuple[int, float]] = []
        for k in range(max(0, left), min(n_bins, center)):
            w = (k - left) / (center - left)
            if w > 0.0:
                weights.append((k, w))
        for k in range(max(0, center), min(n_bins, right + 1)):
            w = (right - k) / (right - center)
            if w > 0.0:
                weights.append((k, w))
        bank.append(weights)
    return bank


def _fft_inplace(
    re: list[float],
    im: list[float],
    bitrev: list[int],
    cos_stages: list[list[float]],
    sin_stages: list[list[float]],
) -> None:
    """In-place iterative radix-2 Cooley-Tukey FFT using precomputed tables."""
    n = len(re)
    for i in range(n):
        j = bitrev[i]
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]

    length = 2
    stage = 0
    while length <= n:
        half = length >> 1
        ctab = cos_stages[stage]
        stab = sin_stages[stage]
        for i in range(0, n, length):
            for k in range(half):
                u_idx = i + k
                v_idx = u_idx + half
                wr = ctab[k]
                wi = stab[k]
                vr = re[v_idx]
                vi = im[v_idx]
                tr = vr * wr - vi * wi
                ti = vr * wi + vi * wr
                ur = re[u_idx]
                ui = im[u_idx]
                re[u_idx] = ur + tr
                im[u_idx] = ui + ti
                re[v_idx] = ur - tr
                im[v_idx] = ui - ti
        length <<= 1
        stage += 1


class WavLoadError(Exception):
    """Raised when a WAV file cannot be opened or decoded."""


def load_wav_pcm16_raw(path: Path) -> tuple[int, int, int, int, array.array]:
    """Read WAV metadata and raw little-endian int16 samples when sampwidth == 2.

    Returns (sample_rate, channels, sampwidth, n_frames, samples_i16).
    If sampwidth != 2, samples_i16 is empty and format validation will report failure.
    """
    if not path.is_file():
        raise WavLoadError(f"file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            comptype = wf.getcomptype()
            if comptype != "NONE":
                raise WavLoadError(f"unsupported compressed WAV type '{comptype}' in {path}")
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            declared_frames = wf.getnframes()
            raw = wf.readframes(declared_frames)
    except (OSError, wave.Error, EOFError) as exc:
        raise WavLoadError(f"failed to read WAV '{path}': {exc}") from exc

    frame_bytes = channels * sampwidth
    actual_frames = len(raw) // frame_bytes if frame_bytes > 0 else 0

    samples = array.array("h")
    if sampwidth == 2 and channels > 0 and actual_frames > 0:
        usable = actual_frames * channels * 2
        samples.frombytes(raw[:usable])
        if sys.byteorder != "little":
            samples.byteswap()
    return sr, channels, sampwidth, actual_frames, samples


def _sum_of_squares_i16(samples: array.array) -> float:
    if hasattr(math, "sumprod"):
        return float(math.sumprod(samples, samples))
    return float(sum(s * s for s in samples))


def _compute_clipping(samples: array.array) -> tuple[int, int]:
    """Return (clipped_count, max_consecutive_clipped) for abs(sample) >= 32767."""
    clipped = 0
    cur_run = 0
    max_run = 0
    thresh = CLIP_LEVEL
    for s in samples:
        if s >= thresh or s <= -thresh:
            clipped += 1
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return clipped, max_run


def _compute_silence_metrics(samples: array.array, sr: int) -> dict[str, float]:
    """Compute leading, trailing, and longest internal silence gap on 20 ms frames."""
    n = len(samples)
    if n == 0 or sr <= 0:
        return {
            "leading_silence_s": 0.0,
            "trailing_silence_s": 0.0,
            "max_internal_silence_s": 0.0,
            "active_duration_s": 0.0,
        }

    frame_len = max(1, round(sr * SILENCE_FRAME_MS / 1000.0))
    thresh_sq_i16 = (SILENCE_FRAME_RMS * 32768.0) ** 2

    active_flags: list[bool] = []
    frame_sizes: list[int] = []
    has_sumprod = hasattr(math, "sumprod")

    for start in range(0, n, frame_len):
        end = start + frame_len
        if end > n:
            end = n
        chunk = samples[start:end]
        clen = end - start
        if clen == 0:
            continue
        if has_sumprod:
            e = float(math.sumprod(chunk, chunk))
        else:
            e = float(sum(s * s for s in chunk))
        active_flags.append((e / clen) >= thresh_sq_i16)
        frame_sizes.append(clen)

    first_active = -1
    last_active = -1
    for idx, is_active in enumerate(active_flags):
        if is_active:
            if first_active == -1:
                first_active = idx
            last_active = idx

    if first_active == -1:
        total_s = n / sr
        return {
            "leading_silence_s": round(total_s, 4),
            "trailing_silence_s": 0.0,
            "max_internal_silence_s": 0.0,
            "active_duration_s": 0.0,
        }

    lead_samples = sum(frame_sizes[:first_active])
    trail_samples = sum(frame_sizes[last_active + 1 :])
    active_samples = sum(frame_sizes[first_active : last_active + 1])

    cur_sil = 0
    max_sil = 0
    for idx in range(first_active, last_active + 1):
        if not active_flags[idx]:
            cur_sil += frame_sizes[idx]
            if cur_sil > max_sil:
                max_sil = cur_sil
        else:
            cur_sil = 0

    return {
        "leading_silence_s": round(lead_samples / sr, 4),
        "trailing_silence_s": round(trail_samples / sr, 4),
        "max_internal_silence_s": round(max_sil / sr, 4),
        "active_duration_s": round(active_samples / sr, 4),
    }


def compute_pearson_corr(a: array.array, b: array.array) -> float:
    """Compute Pearson correlation over min(len(a), len(b)) int16 samples."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    if len(a) != n:
        a = a[:n]
    if len(b) != n:
        b = b[:n]

    sum_a = float(sum(a))
    sum_b = float(sum(b))
    mean_a = sum_a / n
    mean_b = sum_b / n

    if hasattr(math, "sumprod"):
        sum_aa = float(math.sumprod(a, a))
        sum_bb = float(math.sumprod(b, b))
        sum_ab = float(math.sumprod(a, b))
    else:
        sum_aa = float(sum(x * x for x in a))
        sum_bb = float(sum(y * y for y in b))
        sum_ab = float(sum(x * y for x, y in zip(a, b, strict=True)))

    var_a = sum_aa - sum_a * mean_a
    var_b = sum_bb - sum_b * mean_b
    cov = sum_ab - sum_a * mean_b

    # Fall back to explicitly centered accumulation if DC dominates variance.
    if var_a <= 1e-6 * sum_aa or var_b <= 1e-6 * sum_bb:
        var_a = 0.0
        var_b = 0.0
        cov = 0.0
        for x, y in zip(a, b, strict=True):
            dx = x - mean_a
            dy = y - mean_b
            cov += dx * dy
            var_a += dx * dx
            var_b += dy * dy

    denom = math.sqrt(max(0.0, var_a) * max(0.0, var_b))
    if denom <= 1e-12:
        return 0.0
    r = cov / denom
    if r > 1.0:
        return 1.0
    if r < -1.0:
        return -1.0
    return r


def compute_spec_metrics(
    test_i16: array.array,
    ref_i16: array.array,
    sr: int,
) -> tuple[float | None, float | None, float | None, int]:
    """Compute perceptual and linear log-spectrum differences in dB plus spec_corr.

    Uses Hann-windowed STFT (n_fft=512, hop=256) packed into a single complex
    radix-2 FFT per frame pair (test as real, ref as imag). Active frames are
    those where either signal exceeds -60 dB of the overall peak frame energy.

    Returns (avg_spec_diff_db, linear_spec_diff_db, spec_corr, active_frames) where:
      - avg_spec_diff_db is mean absolute difference across 64 log-mel bands
        (consistent with the prototype's perceptual ~1.0 dB baseline).
      - linear_spec_diff_db is mean absolute difference across linear STFT bins
        1..n_fft//2 (inclusive).
      - spec_corr is the Pearson correlation across all (active_frames * 64)
        log-mel dB values of test vs ref over active frames.
    """
    n_fft = STFT_N_FFT
    hop = STFT_HOP
    n_common = min(len(test_i16), len(ref_i16))
    if n_common < n_fft:
        return None, None, None, 0

    bitrev, cos_stages, sin_stages, hann = _FFT_512_TABLES
    bank = _build_mel_filterbank(sr, n_fft, MEL_BANDS)
    scale = PCM16_SCALE
    win_scaled = [w * scale for w in hann]
    n_half = n_fft // 2
    n_frames = 1 + (n_common - n_fft) // hop
    stride_f = max(1, (n_frames + STFT_MAX_FRAMES - 1) // STFT_MAX_FRAMES)
    sampled_indices = range(0, n_frames, stride_f)
    n_sampled = len(sampled_indices)
    lin_eps_sq = SPEC_LOG_EPS * SPEC_LOG_EPS
    mel_eps = SPEC_POWER_EPS
    log10 = math.log10

    re = [0.0] * n_fft
    im = [0.0] * n_fft
    pa = [0.0] * (n_half + 1)
    pb = [0.0] * (n_half + 1)

    frame_energies: list[float] = [0.0] * n_sampled
    frame_mel_diffs: list[float] = [0.0] * n_sampled
    frame_lin_diffs: list[float] = [0.0] * n_sampled
    frame_mel_test: list[list[float]] = []
    frame_mel_ref: list[list[float]] = []
    peak_energy = 0.0
    inv_mels = 1.0 / MEL_BANDS
    inv_half = 1.0 / n_half

    for out_idx, f_idx in enumerate(sampled_indices):
        s = f_idx * hop
        for i in range(n_fft):
            wi = win_scaled[i]
            re[i] = test_i16[s + i] * wi
            im[i] = ref_i16[s + i] * wi

        _fft_inplace(re, im, bitrev, cos_stages, sin_stages)

        # Unpack real FFTs X (test) and Y (ref) from Z = FFT(test + j*ref).
        ea = 0.0
        eb = 0.0
        lin_sum = 0.0
        pa[0] = re[0] * re[0]
        pb[0] = im[0] * im[0]
        for k in range(1, n_half):
            nk = n_fft - k
            zr_k = re[k]
            zi_k = im[k]
            zr_nk = re[nk]
            zi_nk = im[nk]

            xr = 0.5 * (zr_k + zr_nk)
            xi = 0.5 * (zi_k - zi_nk)
            yr = 0.5 * (zi_k + zi_nk)
            yi = 0.5 * (zr_nk - zr_k)

            p1 = xr * xr + xi * xi
            p2 = yr * yr + yi * yi
            pa[k] = p1
            pb[k] = p2
            ea += p1
            eb += p2
            d = 10.0 * (log10(p1 + lin_eps_sq) - log10(p2 + lin_eps_sq))
            lin_sum += d if d >= 0.0 else -d

        xn = re[n_half]
        yn = im[n_half]
        p1_n = xn * xn
        p2_n = yn * yn
        pa[n_half] = p1_n
        pb[n_half] = p2_n
        ea += p1_n
        eb += p2_n
        dn = 10.0 * (log10(p1_n + lin_eps_sq) - log10(p2_n + lin_eps_sq))
        lin_sum += dn if dn >= 0.0 else -dn

        mel_sum = 0.0
        mel_test_vec: list[float] = [0.0] * MEL_BANDS
        mel_ref_vec: list[float] = [0.0] * MEL_BANDS
        for b_idx, weights in enumerate(bank):
            m1 = 0.0
            m2 = 0.0
            for k, w in weights:
                m1 += pa[k] * w
                m2 += pb[k] * w
            db1 = 10.0 * log10(m1 if m1 > mel_eps else mel_eps)
            db2 = 10.0 * log10(m2 if m2 > mel_eps else mel_eps)
            mel_test_vec[b_idx] = db1
            mel_ref_vec[b_idx] = db2
            dm = db1 - db2
            mel_sum += dm if dm >= 0.0 else -dm

        fe_max = ea if ea >= eb else eb
        frame_energies[out_idx] = fe_max
        if fe_max > peak_energy:
            peak_energy = fe_max
        frame_mel_diffs[out_idx] = mel_sum * inv_mels
        frame_lin_diffs[out_idx] = lin_sum * inv_half
        frame_mel_test.append(mel_test_vec)
        frame_mel_ref.append(mel_ref_vec)

    if peak_energy <= 0.0:
        return 0.0, 0.0, 0.0, 0

    energy_thresh = peak_energy * (10.0 ** (SPEC_ACTIVE_DB / 10.0))
    mel_active_sum = 0.0
    lin_active_sum = 0.0
    active_count = 0
    active_test_vals: list[float] = []
    active_ref_vals: list[float] = []
    for out_idx in range(n_sampled):
        if frame_energies[out_idx] > energy_thresh:
            mel_active_sum += frame_mel_diffs[out_idx]
            lin_active_sum += frame_lin_diffs[out_idx]
            active_test_vals.extend(frame_mel_test[out_idx])
            active_ref_vals.extend(frame_mel_ref[out_idx])
            active_count += 1

    if active_count == 0:
        return 0.0, 0.0, 0.0, 0

    n_vals = len(active_test_vals)
    mean_t = math.fsum(active_test_vals) / n_vals
    mean_r = math.fsum(active_ref_vals) / n_vals
    cov = 0.0
    var_t = 0.0
    var_r = 0.0
    for vt, vr in zip(active_test_vals, active_ref_vals, strict=True):
        dt = vt - mean_t
        dr = vr - mean_r
        cov += dt * dr
        var_t += dt * dt
        var_r += dr * dr
    denom = math.sqrt(max(0.0, var_t) * max(0.0, var_r))
    if denom <= 1e-12:
        spec_corr = 0.0
    else:
        spec_corr = cov / denom
        if spec_corr > 1.0:
            spec_corr = 1.0
        elif spec_corr < -1.0:
            spec_corr = -1.0

    return (
        mel_active_sum / active_count,
        lin_active_sum / active_count,
        spec_corr,
        active_count,
    )


def _to_db(x: float) -> float:
    """Convert normalized linear amplitude to dBFS with 1e-12 floor."""
    return 20.0 * math.log10(x if x > DB_EPS else DB_EPS)


def _percentile(sorted_vals: list[float] | list[int], p: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = lo + 1 if lo + 1 < n else n - 1
    frac = pos - lo
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def _compute_acoustic_health(
    samples: array.array,
    sr: int,
    overall_rms: float,
    peak: float,
) -> dict[str, float]:
    """Compute dBFS loudness, 20 ms frame percentiles, and SNR metrics."""
    overall_rms_db = _to_db(overall_rms)
    peak_db = _to_db(peak)

    n = len(samples)
    frame_len = max(1, round(sr * SILENCE_FRAME_MS / 1000.0)) if sr > 0 else 1
    n_frames = n // frame_len

    if n_frames > 0:
        has_sumprod = hasattr(math, "sumprod")
        scale_sq = PCM16_SCALE * PCM16_SCALE
        active_thresh_sq_i16 = (SILENCE_FRAME_RMS * 32768.0) ** 2
        frame_dbs: list[float] = []
        active_sum_sq_i16 = 0.0
        active_frames = 0
        for fi in range(n_frames):
            start = fi * frame_len
            chunk = samples[start : start + frame_len]
            if has_sumprod:
                e = float(math.sumprod(chunk, chunk))
            else:
                e = float(sum(s * s for s in chunk))
            mean_sq_i16 = e / frame_len
            if mean_sq_i16 >= active_thresh_sq_i16:
                active_sum_sq_i16 += e
                active_frames += 1
            f_rms = math.sqrt(mean_sq_i16 * scale_sq)
            if f_rms > 0.0:
                db = 20.0 * math.log10(f_rms)
                frame_dbs.append(db if db > FRAME_FLOOR_DB else FRAME_FLOOR_DB)
            else:
                frame_dbs.append(FRAME_FLOOR_DB)

        if active_frames > 0:
            active_rms = math.sqrt((active_sum_sq_i16 / (active_frames * frame_len)) * scale_sq)
            active_rms_db = _to_db(active_rms)
        else:
            active_rms_db = overall_rms_db

        frame_dbs.sort()
        floor_10th_db = _percentile(frame_dbs, 10.0)
        active_90th_db = _percentile(frame_dbs, 90.0)
        snr_db = active_90th_db - floor_10th_db
    else:
        active_rms_db = overall_rms_db
        floor_10th_db = FRAME_FLOOR_DB
        active_90th_db = FRAME_FLOOR_DB
        snr_db = 0.0

    return {
        "overall_rms_db": round(overall_rms_db, 4),
        "active_rms_db": round(active_rms_db, 4),
        "peak_db": round(peak_db, 4),
        "floor_10th_db": round(floor_10th_db, 4),
        "active_90th_db": round(active_90th_db, 4),
        "snr_db": round(snr_db, 4),
    }


def _compute_clicks(samples: array.array, sr: int) -> dict[str, Any]:
    """DC-immune isolated 2nd-difference click/step detector (pure stdlib).

    Flags an event (10 ms greedy clustering by descending |d2|) when all three hold:
      1. |d2| >= 0.30 (normalized [-1, 1] scale),
      2. |d2| / max(split_ac_rms, 0.005) >= 6.0 (left/right separately demeaned +/-10 ms),
      3. |d2| / max(nb_p90_d2, 0.002) >= 6.0 (p90 of |d2| in +/-10 ms excl. +/-3 samples).
    """
    n = len(samples)
    if n < 3 or sr <= 0:
        return {
            "click_count": 0,
            "max_d2": 0.0,
            "max_click_ratio_p90": 0.0,
        }

    s = samples.tolist()
    n_d2 = n - 2
    cand_thresh_i16 = CLICK_D2_MIN * 32768.0
    max_d2_i16 = 0
    cand_i16: list[tuple[int, int]] = []

    s0 = s[0]
    s1 = s[1]
    for i in range(n_d2):
        s2 = s[i + 2]
        v = s2 - 2 * s1 + s0
        if v < 0:
            v = -v
        if v > max_d2_i16:
            max_d2_i16 = v
        if v >= cand_thresh_i16:
            cand_i16.append((v, i))
        s0 = s1
        s1 = s2

    max_d2 = max_d2_i16 * PCM16_SCALE
    if not cand_i16:
        return {
            "click_count": 0,
            "max_d2": round(max_d2, 5),
            "max_click_ratio_p90": 0.0,
        }

    half_local = max(1, round(sr * CLICK_WINDOW_MS / 1000.0))
    refractory = half_local
    cand_i16.sort(key=lambda item: item[0], reverse=True)
    suppressed = bytearray(n_d2)
    click_count = 0
    max_click_ratio_p90 = 0.0

    for d2_i16, idx_i in cand_i16:
        if suppressed[idx_i]:
            continue
        lo_s = idx_i - refractory + 1
        if lo_s < 0:
            lo_s = 0
        hi_s = idx_i + refractory
        if hi_s > n_d2:
            hi_s = n_d2
        suppressed[lo_s:hi_s] = b"\x01" * (hi_s - lo_s)

        c_pos = idx_i + 1
        sq_sum = 0.0
        ac_count = 0
        l_lo = c_pos - half_local
        if l_lo < 0:
            l_lo = 0
        l_len = c_pos - l_lo
        if l_len > 1:
            l_slice = s[l_lo:c_pos]
            l_mean = sum(l_slice) / l_len
            for val in l_slice:
                diff = val - l_mean
                sq_sum += diff * diff
            ac_count += l_len
        r_start = c_pos + 1
        r_hi = r_start + half_local
        if r_hi > n:
            r_hi = n
        r_len = r_hi - r_start
        if r_len > 1:
            r_slice = s[r_start:r_hi]
            r_mean = sum(r_slice) / r_len
            for val in r_slice:
                diff = val - r_mean
                sq_sum += diff * diff
            ac_count += r_len
        split_ac_rms = math.sqrt(sq_sum / ac_count) * PCM16_SCALE if ac_count > 0 else 0.0

        nlo = idx_i - half_local
        if nlo < 0:
            nlo = 0
        nhi = idx_i + half_local
        if nhi > n_d2:
            nhi = n_d2
        nb_vals: list[int] = []
        l_end = idx_i - 3
        if l_end > nlo:
            for k in range(nlo, l_end):
                dv = s[k + 2] - 2 * s[k + 1] + s[k]
                nb_vals.append(-dv if dv < 0 else dv)
        r_nb_start = idx_i + 4
        if r_nb_start < nhi:
            for k in range(r_nb_start, nhi):
                dv = s[k + 2] - 2 * s[k + 1] + s[k]
                nb_vals.append(-dv if dv < 0 else dv)
        if nb_vals:
            nb_vals.sort()
            nb_p90_d2 = _percentile(nb_vals, 90.0) * PCM16_SCALE
        else:
            nb_p90_d2 = 0.0

        d2_val = d2_i16 * PCM16_SCALE
        rms_denom = split_ac_rms if split_ac_rms > CLICK_RMS_FLOOR else CLICK_RMS_FLOOR
        p90_denom = nb_p90_d2 if nb_p90_d2 > CLICK_NB_P90_FLOOR else CLICK_NB_P90_FLOOR
        ratio_rms = d2_val / rms_denom
        ratio_p90 = d2_val / p90_denom
        if ratio_p90 > max_click_ratio_p90:
            max_click_ratio_p90 = ratio_p90
        if d2_val >= CLICK_D2_MIN and ratio_rms >= CLICK_RATIO_RMS_MIN and ratio_p90 >= CLICK_RATIO_P90_MIN:
            click_count += 1

    return {
        "click_count": click_count,
        "max_d2": round(max_d2, 5),
        "max_click_ratio_p90": round(max_click_ratio_p90, 2),
    }


def _add_check(
    checks: dict[str, dict[str, Any]],
    name: str,
    passed: bool,
    detail: str,
    **values: Any,
) -> None:
    entry: dict[str, Any] = {"passed": bool(passed), "detail": detail}
    entry.update(values)
    checks[name] = entry


def evaluate_audio(
    wav_path: Path,
    *,
    tier: str = "default",
    ref_path: Path | None = None,
    expected_sr: int = 24000,
    expected_samples: int | None = None,
    min_duration: float = 0.1,
    max_length_diff_s: float | None = None,
    max_clip_ratio: float | None = None,
    max_silence_s: float = 1.0,
    min_rms: float = 0.002,
    max_spec_db: float | None = None,
    min_corr: float | None = None,
    min_spec_corr: float | None = None,
    text: str | None = None,
    wer: float | None = None,
) -> dict[str, Any]:
    """Run all configured checks and return a structured result dictionary."""
    if tier not in VALID_TIERS:
        raise ValueError(f"unsupported tier '{tier}' (expected one of {', '.join(VALID_TIERS)})")
    if tier == "tier1" and ref_path is None:
        raise ValueError("tier1 requires ref_path")
    if wer is not None and (not math.isfinite(wer) or wer < 0.0):
        raise ValueError("wer must be a finite non-negative number")

    if tier == "tier1":
        eff_max_spec_db = (
            TIER1_DEFAULTS["max_spec_db"] if max_spec_db is None else max_spec_db
        )
        eff_min_spec_corr: float | None = (
            TIER1_DEFAULTS["min_spec_corr"] if min_spec_corr is None else min_spec_corr
        )
        eff_max_length_diff_s = (
            TIER1_DEFAULTS["max_length_diff_s"] if max_length_diff_s is None else max_length_diff_s
        )
        eff_max_clip_ratio = (
            TIER1_DEFAULTS["max_clip_ratio"] if max_clip_ratio is None else max_clip_ratio
        )
    elif tier == "tier2":
        eff_max_spec_db = 1.5 if max_spec_db is None else max_spec_db
        eff_min_spec_corr = min_spec_corr
        eff_max_length_diff_s = 0.05 if max_length_diff_s is None else max_length_diff_s
        eff_max_clip_ratio = (
            TIER2_THRESHOLDS["max_clip_ratio"] if max_clip_ratio is None else max_clip_ratio
        )
    else:
        eff_max_spec_db = 1.5 if max_spec_db is None else max_spec_db
        eff_min_spec_corr = min_spec_corr
        eff_max_length_diff_s = 0.05 if max_length_diff_s is None else max_length_diff_s
        eff_max_clip_ratio = 0.001 if max_clip_ratio is None else max_clip_ratio

    sr, channels, sampwidth, n_frames, samples = load_wav_pcm16_raw(wav_path)
    duration_s = (n_frames / sr) if sr > 0 else 0.0

    checks: dict[str, dict[str, Any]] = {}
    fmt_errors: list[str] = []
    if channels != 1:
        fmt_errors.append(f"expected 1 channel, got {channels}")
    if sampwidth != 2:
        fmt_errors.append(f"expected PCM16 (2 bytes/sample), got {sampwidth}")
    if sr != expected_sr:
        fmt_errors.append(f"expected sample rate {expected_sr}, got {sr}")
    if n_frames <= 0 or len(samples) == 0:
        fmt_errors.append("WAV contains no audio samples")

    _add_check(
        checks,
        "wav_format",
        not fmt_errors,
        "ok" if not fmt_errors else "; ".join(fmt_errors),
        sample_rate=sr,
        channels=channels,
        sampwidth=sampwidth,
        samples=n_frames,
    )

    metrics: dict[str, Any] = {
        "file": str(wav_path),
        "sample_rate": sr,
        "channels": channels,
        "sampwidth": sampwidth,
        "samples": n_frames,
        "duration_s": round(duration_s, 6),
    }

    # Privacy: never include spoken text in metrics or check output.
    if text is not None:
        stripped_text = text.strip()
        char_count = len(stripped_text)
        chars_per_sec = (char_count / duration_s) if duration_s > 0.0 else 0.0
        metrics["chars"] = char_count
        metrics["chars_per_sec"] = round(chars_per_sec, 4)
    if wer is not None:
        metrics["clip_wer"] = round(wer, 6)

    # If format is not readable mono PCM16, skip sample-level checks cleanly.
    if sampwidth != 2 or channels != 1 or n_frames <= 0 or sr <= 0:
        if ref_path is not None:
            metrics["ref"] = str(ref_path)
        all_passed = all(c["passed"] for c in checks.values())
        return {
            "passed": all_passed,
            "failed_checks": [k for k, v in checks.items() if not v["passed"]],
            "metrics": metrics,
            "checks": checks,
        }

    # 2. RMS / loudness / acoustic health metrics.
    sum_sq_i16 = _sum_of_squares_i16(samples)
    rms = math.sqrt(sum_sq_i16 / len(samples)) * PCM16_SCALE
    peak_i16 = max(abs(min(samples)), abs(max(samples)))
    peak = peak_i16 * PCM16_SCALE
    metrics["rms"] = round(rms, 6)
    metrics["peak"] = round(peak, 6)

    health = _compute_acoustic_health(samples, sr, rms, peak)
    metrics.update(health)

    if tier != "tier2":
        rms_ok = rms >= min_rms
        _add_check(
            checks,
            "min_rms",
            rms_ok,
            f"rms={rms:.6f} >= {min_rms}" if rms_ok else f"rms={rms:.6f} < {min_rms}",
            rms=round(rms, 6),
            threshold=min_rms,
        )
    else:
        lo_db = TIER2_THRESHOLDS["min_overall_rms_db"]
        hi_db = TIER2_THRESHOLDS["max_overall_rms_db"]
        ovr_db = health["overall_rms_db"]
        ovr_ok = lo_db <= ovr_db <= hi_db
        _add_check(
            checks,
            "loudness_overall",
            ovr_ok,
            (
                f"overall_rms_db={ovr_db:.2f} in [{lo_db}, {hi_db}]"
                if ovr_ok
                else f"overall_rms_db={ovr_db:.2f} not in [{lo_db}, {hi_db}]"
            ),
            overall_rms_db=ovr_db,
            min_overall_rms_db=lo_db,
            max_overall_rms_db=hi_db,
        )
        act_min = TIER2_THRESHOLDS["min_active_rms_db"]
        act_db = health["active_rms_db"]
        act_ok = act_db >= act_min
        _add_check(
            checks,
            "loudness_active",
            act_ok,
            (
                f"active_rms_db={act_db:.2f} >= {act_min}"
                if act_ok
                else f"active_rms_db={act_db:.2f} < {act_min}"
            ),
            active_rms_db=act_db,
            min_active_rms_db=act_min,
        )

    # 3. Clipping check.
    clipped_count, max_consec_clip = _compute_clipping(samples)
    clip_ratio = clipped_count / len(samples)
    metrics["clipped_samples"] = clipped_count
    metrics["clip_ratio"] = round(clip_ratio, 6)
    metrics["max_consecutive_clipped"] = max_consec_clip

    if eff_max_clip_ratio == 0.0:
        ratio_ok = clipped_count == 0
    else:
        ratio_ok = clip_ratio <= eff_max_clip_ratio
    consec_limit = (
        0
        if eff_max_clip_ratio == 0.0
        else (
            TIER2_THRESHOLDS["max_consecutive_clipped"]
            if tier == "tier2"
            else MAX_CONSECUTIVE_CLIP
        )
    )
    consec_ok = max_consec_clip <= consec_limit
    clip_ok = ratio_ok and consec_ok
    clip_reasons: list[str] = []
    if not ratio_ok:
        clip_reasons.append(f"clip_ratio={clip_ratio:.6f} > {eff_max_clip_ratio}")
    if not consec_ok:
        clip_reasons.append(
            f"max_consecutive_clipped={max_consec_clip} > {consec_limit}"
        )
    _add_check(
        checks,
        "clipping",
        clip_ok,
        "ok" if clip_ok else "; ".join(clip_reasons),
        clipped_samples=clipped_count,
        clip_ratio=round(clip_ratio, 6),
        max_consecutive_clipped=max_consec_clip,
        max_clip_ratio=eff_max_clip_ratio,
    )

    # 3b. DC-immune isolated 2nd-difference click metrics (and check in tier1/tier2).
    clicks = _compute_clicks(samples, sr)
    metrics.update(clicks)
    if tier in ("tier1", "tier2"):
        click_limit = (
            TIER1_DEFAULTS["max_click_count"]
            if tier == "tier1"
            else TIER2_THRESHOLDS["max_click_count"]
        )
        click_ok = clicks["click_count"] <= click_limit
        _add_check(
            checks,
            "clicks",
            click_ok,
            (
                "ok"
                if click_ok
                else f"click_count={clicks['click_count']} > {click_limit}"
            ),
            click_count=clicks["click_count"],
            max_click_count=click_limit,
            max_d2=clicks["max_d2"],
            max_click_ratio_p90=clicks["max_click_ratio_p90"],
        )

    # 3c. Noise floor & SNR checks in tier2.
    if tier == "tier2":
        floor_max = TIER2_THRESHOLDS["max_floor_10th_db"]
        floor_db = health["floor_10th_db"]
        floor_ok = floor_db <= floor_max
        _add_check(
            checks,
            "noise_floor",
            floor_ok,
            (
                f"floor_10th_db={floor_db:.2f} <= {floor_max}"
                if floor_ok
                else f"floor_10th_db={floor_db:.2f} > {floor_max}"
            ),
            floor_10th_db=floor_db,
            max_floor_10th_db=floor_max,
        )
        snr_min = TIER2_THRESHOLDS["min_snr_db"]
        snr_val = health["snr_db"]
        snr_ok = snr_val >= snr_min
        _add_check(
            checks,
            "snr",
            snr_ok,
            (
                f"snr_db={snr_val:.2f} >= {snr_min}"
                if snr_ok
                else f"snr_db={snr_val:.2f} < {snr_min}"
            ),
            snr_db=snr_val,
            min_snr_db=snr_min,
        )

    # 4. Internal silence check.
    sil = _compute_silence_metrics(samples, sr)
    metrics.update(sil)
    if tier != "tier1":
        eff_max_silence_s = (
            min(max_silence_s, TIER2_THRESHOLDS["max_internal_silence_s"])
            if tier == "tier2" and max_silence_s == 1.0
            else max_silence_s
        )
        sil_ok = sil["max_internal_silence_s"] <= eff_max_silence_s
        _add_check(
            checks,
            "internal_silence",
            sil_ok,
            (
                f"max_internal_silence_s={sil['max_internal_silence_s']:.4f} <= {eff_max_silence_s}"
                if sil_ok
                else f"max_internal_silence_s={sil['max_internal_silence_s']:.4f} > {eff_max_silence_s}"
            ),
            max_internal_silence_s=sil["max_internal_silence_s"],
            max_silence_s=eff_max_silence_s,
        )

    # 4b. Speaking rate & clip WER checks in tier2.
    if tier == "tier2" and text is not None:
        cps = metrics["chars_per_sec"]
        cps_min = TIER2_THRESHOLDS["min_chars_per_sec"]
        cps_max = TIER2_THRESHOLDS["max_chars_per_sec"]
        cps_ok = cps_min <= cps <= cps_max
        _add_check(
            checks,
            "speaking_rate",
            cps_ok,
            (
                f"chars_per_sec={cps:.2f} in [{cps_min}, {cps_max}]"
                if cps_ok
                else f"chars_per_sec={cps:.2f} not in [{cps_min}, {cps_max}]"
            ),
            chars_per_sec=cps,
            chars=metrics["chars"],
            min_chars_per_sec=cps_min,
            max_chars_per_sec=cps_max,
        )
    if tier == "tier2" and wer is not None:
        wer_max = TIER2_THRESHOLDS["max_clip_wer"]
        wer_ok = wer <= wer_max
        _add_check(
            checks,
            "clip_wer",
            wer_ok,
            (
                f"clip_wer={wer:.4f} <= {wer_max}"
                if wer_ok
                else f"clip_wer={wer:.4f} > {wer_max}"
            ),
            clip_wer=metrics["clip_wer"],
            max_clip_wer=wer_max,
        )

    # 5. Minimum duration & optional expected sample count check.
    dur_ok = duration_s >= min_duration
    len_reasons: list[str] = []
    if not dur_ok:
        len_reasons.append(f"duration_s={duration_s:.4f} < min_duration={min_duration}")

    if expected_samples is not None:
        exp_diff = n_frames - expected_samples
        exp_diff_s = abs(exp_diff) / sr
        metrics["expected_samples"] = expected_samples
        metrics["expected_samples_diff"] = exp_diff
        if tier != "tier2":
            if eff_max_length_diff_s == 0.0:
                if n_frames != expected_samples:
                    len_reasons.append(
                        f"samples={n_frames} != expected_samples={expected_samples} (diff={exp_diff})"
                    )
            elif exp_diff_s > eff_max_length_diff_s:
                len_reasons.append(
                    f"abs(samples - expected_samples)/sr={exp_diff_s:.4f}s > {eff_max_length_diff_s}s"
                )

    # 5b, 6, 7. Reference comparisons.
    if ref_path is not None:
        ref_sr, ref_ch, ref_sw, ref_frames, ref_samples = load_wav_pcm16_raw(ref_path)
        ref_dur = (ref_frames / ref_sr) if ref_sr > 0 else 0.0
        metrics["ref"] = str(ref_path)
        metrics["ref_sample_rate"] = ref_sr
        metrics["ref_samples"] = ref_frames
        metrics["ref_duration_s"] = round(ref_dur, 6)

        if ref_ch != 1 or ref_sw != 2 or ref_frames <= 0 or ref_sr != sr:
            _add_check(
                checks,
                "ref_format",
                False,
                (
                    f"reference mismatch or invalid PCM16 mono WAV "
                    f"(ref sr={ref_sr} ch={ref_ch} sw={ref_sw} n={ref_frames}, test sr={sr})"
                ),
            )
        else:
            length_diff_s = duration_s - ref_dur
            metrics["length_diff_s"] = round(length_diff_s, 6)
            dur_ratio = (duration_s / ref_dur) if ref_dur > 0.0 else None
            metrics["dur_ratio"] = round(dur_ratio, 6) if dur_ratio is not None else None

            ref_rms = math.sqrt(_sum_of_squares_i16(ref_samples) / len(ref_samples)) * PCM16_SCALE
            ref_overall_rms_db = _to_db(ref_rms)
            abs_rms_diff_db = abs(health["overall_rms_db"] - round(ref_overall_rms_db, 4))
            metrics["abs_rms_diff_db"] = round(abs_rms_diff_db, 4)

            if tier != "tier2":
                if eff_max_length_diff_s == 0.0:
                    if n_frames != ref_frames:
                        len_reasons.append(
                            f"samples={n_frames} != ref_samples={ref_frames} "
                            f"(diff={n_frames - ref_frames})"
                        )
                elif abs(length_diff_s) > eff_max_length_diff_s:
                    len_reasons.append(
                        f"abs(dur - ref_dur)={abs(length_diff_s):.4f}s > {eff_max_length_diff_s}s"
                    )
            else:
                rms_diff_max = TIER2_THRESHOLDS["max_abs_rms_diff_db"]
                rms_diff_ok = abs_rms_diff_db <= rms_diff_max
                _add_check(
                    checks,
                    "ref_rms_diff",
                    rms_diff_ok,
                    (
                        f"abs_rms_diff_db={abs_rms_diff_db:.2f} <= {rms_diff_max}"
                        if rms_diff_ok
                        else f"abs_rms_diff_db={abs_rms_diff_db:.2f} > {rms_diff_max}"
                    ),
                    abs_rms_diff_db=metrics["abs_rms_diff_db"],
                    max_abs_rms_diff_db=rms_diff_max,
                )
                dr_min = TIER2_THRESHOLDS["dur_ratio_min"]
                dr_max = TIER2_THRESHOLDS["dur_ratio_max"]
                dr_ok = dur_ratio is not None and dr_min <= dur_ratio <= dr_max
                _add_check(
                    checks,
                    "dur_ratio",
                    dr_ok,
                    (
                        f"dur_ratio={dur_ratio:.4f} in [{dr_min}, {dr_max}]"
                        if dr_ok and dur_ratio is not None
                        else f"dur_ratio={dur_ratio} not in [{dr_min}, {dr_max}]"
                    ),
                    dur_ratio=metrics["dur_ratio"],
                    dur_ratio_min=dr_min,
                    dur_ratio_max=dr_max,
                )

            avg_spec_diff_db, linear_spec_diff_db, spec_corr, active_spec_frames = (
                compute_spec_metrics(samples, ref_samples, sr)
            )
            metrics["spec_active_frames"] = active_spec_frames
            if (
                avg_spec_diff_db is None
                or linear_spec_diff_db is None
                or spec_corr is None
            ):
                metrics["avg_spec_diff_db"] = None
                metrics["linear_spec_diff_db"] = None
                metrics["spec_corr"] = None
                if tier != "tier2":
                    _add_check(
                        checks,
                        "spec_db",
                        False,
                        f"audio too short for {STFT_N_FFT}-point STFT",
                        avg_spec_diff_db=None,
                        max_spec_db=eff_max_spec_db,
                    )
                    if eff_min_spec_corr is not None:
                        _add_check(
                            checks,
                            "spec_corr",
                            False,
                            f"audio too short for {STFT_N_FFT}-point STFT",
                            spec_corr=None,
                            min_spec_corr=eff_min_spec_corr,
                        )
            else:
                spec_val = round(avg_spec_diff_db, 4)
                lin_val = round(linear_spec_diff_db, 4)
                spec_corr_val = round(spec_corr, 6)
                metrics["avg_spec_diff_db"] = spec_val
                metrics["linear_spec_diff_db"] = lin_val
                metrics["spec_corr"] = spec_corr_val
                if tier != "tier2":
                    spec_ok = avg_spec_diff_db <= eff_max_spec_db
                    _add_check(
                        checks,
                        "spec_db",
                        spec_ok,
                        (
                            f"avg_spec_diff_db={spec_val:.4f} <= {eff_max_spec_db}"
                            if spec_ok
                            else f"avg_spec_diff_db={spec_val:.4f} > {eff_max_spec_db}"
                        ),
                        avg_spec_diff_db=spec_val,
                        linear_spec_diff_db=lin_val,
                        max_spec_db=eff_max_spec_db,
                        active_frames=active_spec_frames,
                    )
                    if eff_min_spec_corr is not None:
                        sc_ok = spec_corr >= eff_min_spec_corr
                        _add_check(
                            checks,
                            "spec_corr",
                            sc_ok,
                            (
                                f"spec_corr={spec_corr_val:.6f} >= {eff_min_spec_corr}"
                                if sc_ok
                                else f"spec_corr={spec_corr_val:.6f} < {eff_min_spec_corr}"
                            ),
                            spec_corr=spec_corr_val,
                            min_spec_corr=eff_min_spec_corr,
                            active_frames=active_spec_frames,
                        )

            pearson_corr = compute_pearson_corr(samples, ref_samples)
            corr_val = round(pearson_corr, 6)
            metrics["pearson_corr"] = corr_val
            if tier != "tier2" and min_corr is not None:
                corr_ok = pearson_corr >= min_corr
                _add_check(
                    checks,
                    "min_corr",
                    corr_ok,
                    (
                        f"pearson_corr={corr_val:.6f} >= {min_corr}"
                        if corr_ok
                        else f"pearson_corr={corr_val:.6f} < {min_corr}"
                    ),
                    pearson_corr=corr_val,
                    min_corr=min_corr,
                )

    _add_check(
        checks,
        "length",
        not len_reasons,
        "ok" if not len_reasons else "; ".join(len_reasons),
        duration_s=round(duration_s, 6),
        min_duration=min_duration,
    )

    failed_checks = [name for name, res in checks.items() if not res["passed"]]
    return {
        "passed": not failed_checks,
        "failed_checks": failed_checks,
        "metrics": metrics,
        "checks": checks,
    }


def evaluate_corpus_tier2(
    clip_results: list[dict[str, Any]],
    total_edits: int | None = None,
    total_ref_words: int | None = None,
) -> dict[str, Any]:
    """Evaluate corpus-level Tier-2 thresholds across evaluated clip results."""
    n_clips = len(clip_results)
    checks: dict[str, dict[str, Any]] = {}

    clips_passed = sum(1 for r in clip_results if r.get("passed", False))
    all_clips_ok = n_clips > 0 and clips_passed == n_clips
    _add_check(
        checks,
        "all_clips_passed",
        all_clips_ok,
        (
            f"{clips_passed}/{n_clips} clips passed"
            if n_clips > 0
            else "corpus is empty"
        ),
        clips_passed=clips_passed,
        clips_total=n_clips,
    )

    total_clicks = sum(int(r.get("metrics", {}).get("click_count", 0)) for r in clip_results)
    mean_click_rate = (total_clicks / n_clips) if n_clips > 0 else 0.0
    max_click_rate = TIER2_THRESHOLDS["corpus_max_mean_click_rate"]
    click_ok = mean_click_rate <= max_click_rate
    _add_check(
        checks,
        "mean_click_rate",
        click_ok,
        (
            f"mean_click_rate={mean_click_rate:.6f} <= {max_click_rate}"
            if click_ok
            else f"mean_click_rate={mean_click_rate:.6f} > {max_click_rate}"
        ),
        total_clicks=total_clicks,
        mean_click_rate=round(mean_click_rate, 6),
        max_mean_click_rate=max_click_rate,
    )

    metrics: dict[str, Any] = {
        "clips_total": n_clips,
        "clips_passed": clips_passed,
        "clips_failed": n_clips - clips_passed,
        "total_clicks": total_clicks,
        "mean_click_rate": round(mean_click_rate, 6),
    }

    if total_edits is not None or total_ref_words is not None:
        if (
            total_edits is None
            or total_ref_words is None
            or total_ref_words < 0
            or total_edits < 0
        ):
            raise ValueError(
                "total_edits and total_ref_words must both be non-negative integers"
            )
        if total_ref_words == 0:
            agg_wer = 0.0 if total_edits == 0 else float("inf")
        else:
            agg_wer = total_edits / total_ref_words
        wer_max = TIER2_THRESHOLDS["corpus_max_wer"]
        wer_ok = agg_wer <= wer_max
        agg_wer_out = round(agg_wer, 6) if math.isfinite(agg_wer) else None
        metrics["total_edits"] = total_edits
        metrics["total_ref_words"] = total_ref_words
        metrics["aggregate_wer"] = agg_wer_out
        _add_check(
            checks,
            "aggregate_wer",
            wer_ok,
            (
                f"aggregate_wer={agg_wer:.6f} <= {wer_max}"
                if wer_ok
                else f"aggregate_wer={agg_wer:.6f} > {wer_max}"
            ),
            aggregate_wer=agg_wer_out,
            max_aggregate_wer=wer_max,
            total_edits=total_edits,
            total_ref_words=total_ref_words,
        )

    failed_checks = [name for name, res in checks.items() if not res["passed"]]
    return {
        "passed": not failed_checks,
        "failed_checks": failed_checks,
        "metrics": metrics,
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automatic audio quality and reference-comparison checker for siren."
    )
    parser.add_argument("wav_path", type=Path, help="Path to mono PCM16 WAV file to check.")
    parser.add_argument(
        "--tier",
        choices=VALID_TIERS,
        default="default",
        help="Evaluation tier: default (backwards compatible), tier1, or tier2 (default: default).",
    )
    parser.add_argument("--ref", type=Path, default=None, help="Optional reference WAV path.")
    parser.add_argument(
        "--expected-sr", type=int, default=24000, help="Expected sample rate in Hz (default: 24000)."
    )
    parser.add_argument(
        "--expected-samples",
        type=int,
        default=None,
        help="Optional expected sample count (tolerance via --max-length-diff-s).",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.1,
        help="Minimum allowed duration in seconds (default: 0.1).",
    )
    parser.add_argument(
        "--max-length-diff-s",
        type=float,
        default=None,
        help="Maximum duration difference in seconds vs --ref / --expected-samples "
        "(default: 0.05 in default, 0.0 in tier1).",
    )
    parser.add_argument(
        "--max-clip-ratio",
        type=float,
        default=None,
        help="Maximum allowed fraction of clipped samples at +/-32767 "
        "(default: 0.001 in default/tier2, 0.0 in tier1).",
    )
    parser.add_argument(
        "--max-silence-s",
        type=float,
        default=1.0,
        help="Maximum allowed internal silence gap in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=0.002,
        help="Minimum allowed normalized RMS level in [0, 1] (default: 0.002).",
    )
    parser.add_argument(
        "--max-spec-db",
        type=float,
        default=None,
        help="Maximum allowed average log-magnitude spectrum difference in dB "
        "(default: 1.5 in default, 0.5 in tier1).",
    )
    parser.add_argument(
        "--min-corr",
        type=float,
        default=None,
        help="Optional minimum waveform Pearson correlation when --ref is given.",
    )
    parser.add_argument(
        "--min-spec-corr",
        type=float,
        default=None,
        help="Optional minimum 64-band log-mel spectrum Pearson correlation when --ref is given "
        "(default: 0.998 in tier1).",
    )
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument(
        "--text",
        type=str,
        default=None,
        help="Optional prompt text for speaking-rate calculation (never logged or emitted).",
    )
    text_group.add_argument(
        "--text-file",
        type=Path,
        default=None,
        help="Optional file containing prompt text for speaking-rate calculation (never logged or emitted).",
    )
    parser.add_argument(
        "--wer",
        type=float,
        default=None,
        help="Optional pre-computed non-negative clip WER (may exceed 1.0 on insertions; enforced <= 0.25 in tier2).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to also write the JSON summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.tier == "tier1" and args.ref is None:
        print("error: --tier tier1 requires --ref", file=sys.stderr)
        return 2
    if args.expected_sr <= 0:
        print("error: --expected-sr must be positive", file=sys.stderr)
        return 2
    if args.max_clip_ratio is not None and (args.max_clip_ratio < 0.0 or args.max_clip_ratio > 1.0):
        print("error: --max-clip-ratio must be in [0, 1]", file=sys.stderr)
        return 2
    if (
        (args.max_length_diff_s is not None and args.max_length_diff_s < 0.0)
        or args.max_silence_s < 0.0
        or args.min_duration < 0.0
    ):
        print("error: duration and silence thresholds must be non-negative", file=sys.stderr)
        return 2
    if args.wer is not None and (not math.isfinite(args.wer) or args.wer < 0.0):
        print("error: --wer must be a finite non-negative number", file=sys.stderr)
        return 2

    text_val: str | None = args.text
    if args.text_file is not None:
        try:
            text_val = args.text_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            print(f"error: failed to read text file '{args.text_file}': {exc}", file=sys.stderr)
            return 2

    try:
        result = evaluate_audio(
            args.wav_path,
            tier=args.tier,
            ref_path=args.ref,
            expected_sr=args.expected_sr,
            expected_samples=args.expected_samples,
            min_duration=args.min_duration,
            max_length_diff_s=args.max_length_diff_s,
            max_clip_ratio=args.max_clip_ratio,
            max_silence_s=args.max_silence_s,
            min_rms=args.min_rms,
            max_spec_db=args.max_spec_db,
            min_corr=args.min_corr,
            min_spec_corr=args.min_spec_corr,
            text=text_val,
            wer=args.wer,
        )
    except (WavLoadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(result, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
