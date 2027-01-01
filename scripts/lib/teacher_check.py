#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Teacher-forced cross-ISA stage verifier and binary trace reader for Siren.

Autoregressive Q8_0-activation models (Phonon, Soprano) amplify ~1e-8..1e-6
cross-ISA f32 rounding differences across dynamic Q8_0 half-integer boundaries,
so free-running cross-ISA waveform SNR is not a valid kernel-correctness gate.
Instead, this module validates:
  1. Exact input, RNG, and flow-noise identity between PC and device traces.
  2. Tight pre-cascade Layer-0 and deterministic stage limits (voice_proj,
     flow_latents, Mimi layers/audio, Vocos) that immediately catch real faults.
  3. Post-cascade Q8_0 transformer limits (intermediate layers, final layers,
     logits, teacher-forced flips) derived from measured 1-ULP PC nudge spread
     and FP32-activation ground-truth parity.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

TRACE_MAGIC = b"SIRTDG01"
TRACE_VERSION = 1
FAMILY_TAG_PHONON = 1
FAMILY_TAG_SOPRANO = 2

# Must match `MAX_REPORTED_FLIPS` in crates/siren-families/src/soprano/teacher_diag.rs.
SOPRANO_MAX_REPORTED_FLIPS = 20

# Limits derived from measured 1-ULP PC nudge spread and FP32-activation truth:
#   Phonon:
#     voice_proj:      obs max=7.15e-7, rmse=5.35e-8
#     prefill/step0 L0: obs rmse=8.9e-9..1.1e-8, max=3.0e-8..6.0e-8 (pre-cascade!)
#     prefill/step0 L1+: obs rmse=1.3e-5..2.0e-3, cos=0.99983..1.0 (post-cascade)
#     backbone_h:      obs 1-ULP nudge 4.1e-3..7.6e-3 (cos 0.99989), phone 7.9e-3..8.1e-3 (cos 0.99987)
#     eos_scores:      obs 1-ULP nudge max=0.116, phone max=0.127; margin > 4.5
#     flow_latents:    obs rmse=2.0e-7, max=1.5e-6
#     mimi_layer_*:    obs rmse=1.2e-7..2.1e-7, max=6.0e-7..1.2e-6
#     mimi_audio:      obs snr=117.8..120.1 dB, max=2.5e-6
PHONON_LIMITS: dict[str, Any] = {
    "voice_proj_max_abs": 1e-5,
    "voice_proj_rmse": 1e-6,
    "layer0_rmse": 1e-6,
    "layer0_max_abs": 1e-5,
    "layer0_min_cos": 0.999999,
    "mid_layer_rmse": 2e-2,
    "mid_layer_min_cos": 0.999,
    "backbone_h_rmse": 2e-2,
    "backbone_h_min_cos": 0.999,
    "eos_max_abs": 0.35,
    "eos_margin_require_match": 0.5,
    "flow_rmse": 1e-5,
    "flow_max_abs": 1e-4,
    "flow_min_cos": 0.99999,
    "mimi_layer_rmse": 1e-5,
    "mimi_layer_max_abs": 1e-4,
    "mimi_layer_min_cos": 0.99999,
    "mimi_min_snr_db": 100.0,
    "mimi_min_cos": 0.99999,
    "mimi_max_abs": 1e-4,
}

#   Soprano:
#     prefill/step0 L0:  obs rmse=1.5e-7..3.3e-7, max=1.9e-6..3.8e-6 (rel ~2e-7, pre-cascade!)
#     prefill/step0 L1+: obs rmse=2.4e-7..1.54e-1, cos=0.99991..1.0 (post-cascade)
#     step0_logits:      obs PC-vs-FP32 0.030/0.082, phone 0.015..0.034 / 0.052..0.096 (cos 0.99997)
#     lm_hidden:         obs phone rmse=0.013..0.015 (cos 0.99989..0.99991)
#     lm_teacher_forced: obs PC-vs-FP32 7/363 (1.9%, max_t1=0.193),
#                        1-ULP nudge 2..6/363 (max_margin=0.024),
#                        phone 11/363 (3.0%, max_margin=0.041, max_t1=0.189)
#     vocos_audio:       obs snr=109.2..115.4 dB, max=5.7e-6
SOPRANO_LIMITS: dict[str, Any] = {
    "layer0_rmse": 2e-5,
    "layer0_max_abs": 1e-4,
    "layer0_min_cos": 0.999999,
    "mid_layer_rmse": 0.30,
    "mid_layer_min_cos": 0.999,
    "layer16_rmse": 0.30,
    "layer16_min_cos": 0.999,
    "step0_logits_rmse": 0.08,
    "step0_logits_max_abs": 0.25,
    "step0_logits_min_cos": 0.999,
    "lm_hidden_rmse": 0.04,
    "lm_hidden_min_cos": 0.999,
    "lm_max_top1_val_err": 0.40,
    "lm_max_flip_pc_margin": 0.15,
    "lm_max_flip_rate": 0.08,
    "vocos_min_snr_db": 95.0,
    "vocos_min_cos": 0.99999,
    "vocos_max_abs": 1e-4,
}

PHONON_BASE_REQUIRED_STAGES = (
    "voice_proj",
    "prefill_layer_0",
    "backbone_h",
    "eos_scores",
    "flow_latents",
    "mimi_audio",
)

SOPRANO_BASE_REQUIRED_STAGES = (
    "prefill_layer_0",
    "prefill_layer_16",
    "step0_logits",
    "lm_teacher_forced",
    "vocos_audio",
)

_LAYER_STAGE_RE = re.compile(r"^(prefill|step0)_layer_(\d+)$")
_MIMI_LAYER_STAGE_RE = re.compile(r"^mimi_layer_(\d+)$")


class TraceFormatError(ValueError):
    """Raised when a binary teacher-trace file is malformed or truncated."""


class _TraceReader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def _need(self, n: int) -> None:
        if n < 0 or self._pos + n > len(self._data):
            raise TraceFormatError(
                f"unexpected EOF at offset {self._pos} (need {n} bytes, total {len(self._data)})"
            )

    def read_bytes(self, n: int) -> bytes:
        self._need(n)
        out = self._data[self._pos : self._pos + n]
        self._pos += n
        return out

    def u32(self) -> int:
        self._need(4)
        val = struct.unpack_from("<I", self._data, self._pos)[0]
        self._pos += 4
        return int(val)

    def i32(self) -> int:
        self._need(4)
        val = struct.unpack_from("<i", self._data, self._pos)[0]
        self._pos += 4
        return int(val)

    def u64(self) -> int:
        self._need(8)
        val = struct.unpack_from("<Q", self._data, self._pos)[0]
        self._pos += 8
        return int(val)

    def f32(self) -> float:
        self._need(4)
        val = struct.unpack_from("<f", self._data, self._pos)[0]
        self._pos += 4
        return float(val)

    def i32_vec(self) -> list[int]:
        n = self.u64()
        self._need(n * 4)
        vals = list(struct.unpack_from(f"<{n}i", self._data, self._pos))
        self._pos += n * 4
        return vals

    def f32_vec(self) -> list[float]:
        n = self.u64()
        self._need(n * 4)
        vals = list(struct.unpack_from(f"<{n}f", self._data, self._pos))
        self._pos += n * 4
        return vals

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos


def _read_header(reader: _TraceReader, expected_tag: int) -> None:
    magic = reader.read_bytes(len(TRACE_MAGIC))
    if magic != TRACE_MAGIC:
        raise TraceFormatError(f"bad trace magic: {magic!r} (expected {TRACE_MAGIC!r})")
    version = reader.u32()
    if version != TRACE_VERSION:
        raise TraceFormatError(f"unsupported trace version {version} (expected {TRACE_VERSION})")
    tag = reader.u32()
    if tag != expected_tag:
        raise TraceFormatError(f"unexpected family tag {tag} (expected {expected_tag})")


def read_phonon_trace(path: Path | str) -> dict[str, Any]:
    """Read a binary Phonon teacher trace matching `PhononTrace::write_to`."""
    reader = _TraceReader(Path(path).read_bytes())
    _read_header(reader, FAMILY_TAG_PHONON)
    trace: dict[str, Any] = {
        "sample_rate": reader.u32(),
        "n_layers": reader.u32(),
        "d_model": reader.u32(),
        "latent_dim": reader.u32(),
        "n_mimi_layers": reader.u32(),
        "d_mimi": reader.u32(),
        "n_voice": reader.u32(),
        "n_steps_gen": reader.u32(),
        "n_frames_kept": reader.u32(),
        "frames_after": reader.u32(),
        "seed": reader.u64(),
        "noise_std": reader.f32(),
        "eos_threshold": reader.f32(),
        "eos_step": reader.i32(),
        "voice_emb": reader.f32_vec(),
        "prompt_tokens": reader.i32_vec(),
        "prefill_layers": reader.f32_vec(),
        "step0_layers": reader.f32_vec(),
        "backbone_h": reader.f32_vec(),
        "eos_scores": reader.f32_vec(),
        "flow_noise": reader.f32_vec(),
        "latents": reader.f32_vec(),
        "mimi_layers": reader.f32_vec(),
        "audio": reader.f32_vec(),
    }
    if reader.remaining != 0:
        raise TraceFormatError(
            f"Phonon trace {path} has {reader.remaining} unexpected trailing bytes"
        )
    expected_noise = trace["n_steps_gen"] * trace["latent_dim"]
    if len(trace["flow_noise"]) != expected_noise:
        raise TraceFormatError(
            f"Phonon trace {path}: flow_noise len {len(trace['flow_noise'])} "
            f"!= n_steps_gen*latent_dim ({expected_noise})"
        )
    return trace


def read_soprano_trace(path: Path | str) -> dict[str, Any]:
    """Read a binary Soprano teacher trace matching `SopranoTrace::write_to`."""
    reader = _TraceReader(Path(path).read_bytes())
    _read_header(reader, FAMILY_TAG_SOPRANO)
    trace: dict[str, Any] = {
        "sample_rate": reader.u32(),
        "n_layers": reader.u32(),
        "d_model": reader.u32(),
        "vocab_size": reader.u32(),
        "stop_id": reader.i32(),
        "n_hid": reader.u32(),
        "prompt_tokens": reader.i32_vec(),
        "gen_tokens": reader.i32_vec(),
        "prefill_layers": reader.f32_vec(),
        "step0_layers": reader.f32_vec(),
        "pc_top1_id": reader.i32_vec(),
        "pc_top1_val": reader.f32_vec(),
        "pc_top2_id": reader.i32_vec(),
        "pc_top2_val": reader.f32_vec(),
        "step0_logits": reader.f32_vec(),
        "audio_hidden": reader.f32_vec(),
        "audio": reader.f32_vec(),
    }
    if reader.remaining != 0:
        raise TraceFormatError(
            f"Soprano trace {path} has {reader.remaining} unexpected trailing bytes"
        )
    n_gen = len(trace["gen_tokens"])
    for key in ("pc_top1_id", "pc_top1_val", "pc_top2_id", "pc_top2_val"):
        if len(trace[key]) != n_gen:
            raise TraceFormatError(
                f"Soprano trace {path}: {key} len {len(trace[key])} != gen_tokens len {n_gen}"
            )
    return trace


def check_trace_pair_phonon(
    pc_trace: dict[str, Any],
    dev_trace: dict[str, Any],
    *,
    voice_emb_max_abs: float = 1e-5,
) -> dict[str, Any]:
    """Verify exact RNG/input/noise parity between PC and device Phonon traces."""
    failures: list[str] = []
    for key in ("sample_rate", "seed", "noise_std", "eos_threshold", "frames_after"):
        if pc_trace[key] != dev_trace[key]:
            failures.append(f"{key} mismatch: pc={pc_trace[key]!r} dev={dev_trace[key]!r}")
    if pc_trace["prompt_tokens"] != dev_trace["prompt_tokens"]:
        failures.append(
            f"prompt_tokens mismatch: pc_len={len(pc_trace['prompt_tokens'])} "
            f"dev_len={len(dev_trace['prompt_tokens'])}"
        )

    pc_noise_len = len(pc_trace["flow_noise"])
    dev_noise_len = len(dev_trace["flow_noise"])
    n_noise = min(pc_noise_len, dev_noise_len)
    if n_noise == 0:
        failures.append("flow_noise is empty")
        noise_max_diff = float("nan")
    else:
        noise_max_diff = max(
            abs(pc_trace["flow_noise"][i] - dev_trace["flow_noise"][i]) for i in range(n_noise)
        )
        if noise_max_diff != 0.0:
            failures.append(f"flow_noise_max_diff={noise_max_diff:.6e} (must be 0.0 bit-exact)")
        if pc_trace["n_steps_gen"] == dev_trace["n_steps_gen"] and pc_noise_len != dev_noise_len:
            failures.append(
                f"flow_noise length mismatch: pc={pc_noise_len} dev={dev_noise_len}"
            )

    if len(pc_trace["voice_emb"]) != len(dev_trace["voice_emb"]) or not pc_trace["voice_emb"]:
        failures.append(
            f"voice_emb length mismatch: pc={len(pc_trace['voice_emb'])} "
            f"dev={len(dev_trace['voice_emb'])}"
        )
        voice_max_diff = float("nan")
    else:
        voice_max_diff = max(
            abs(a - b) for a, b in zip(pc_trace["voice_emb"], dev_trace["voice_emb"], strict=True)
        )
        if not math.isfinite(voice_max_diff) or voice_max_diff > voice_emb_max_abs:
            failures.append(
                f"voice_emb max_abs_diff={voice_max_diff:.6e} > {voice_emb_max_abs:.1e}"
            )

    return {
        "passed": not failures,
        "failures": failures,
        "seed": pc_trace["seed"],
        "prompt_len": len(pc_trace["prompt_tokens"]),
        "flow_noise_compared": n_noise,
        "flow_noise_max_diff": noise_max_diff,
        "voice_emb_max_diff": voice_max_diff,
    }


def check_trace_pair_soprano(
    pc_trace: dict[str, Any],
    dev_trace: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact config/prompt parity and summarize free-running first diff."""
    failures: list[str] = []
    for key in ("sample_rate", "stop_id", "vocab_size"):
        if pc_trace[key] != dev_trace[key]:
            failures.append(f"{key} mismatch: pc={pc_trace[key]!r} dev={dev_trace[key]!r}")
    if pc_trace["prompt_tokens"] != dev_trace["prompt_tokens"]:
        failures.append(
            f"prompt_tokens mismatch: pc_len={len(pc_trace['prompt_tokens'])} "
            f"dev_len={len(dev_trace['prompt_tokens'])}"
        )

    ov = min(len(pc_trace["gen_tokens"]), len(dev_trace["gen_tokens"]))
    first_diff = next(
        (t for t in range(ov) if pc_trace["gen_tokens"][t] != dev_trace["gen_tokens"][t]),
        -1,
    )
    diff_info: dict[str, Any] | None = None
    if first_diff >= 0:
        for side, tr in (("pc", pc_trace), ("dev", dev_trace)):
            for key in ("pc_top1_id", "pc_top1_val", "pc_top2_id", "pc_top2_val"):
                if first_diff >= len(tr[key]):
                    failures.append(f"{side} trace truncated: {key} len {len(tr[key])} <= {first_diff}")
        if not failures:
            pc_t1 = pc_trace["pc_top1_id"][first_diff]
            pc_t2 = pc_trace["pc_top2_id"][first_diff]
            dev_t1 = dev_trace["pc_top1_id"][first_diff]
            dev_t2 = dev_trace["pc_top2_id"][first_diff]
            diff_info = {
                "step": first_diff,
                "pc_top1_id": pc_t1,
                "pc_top2_id": pc_t2,
                "pc_gap": pc_trace["pc_top1_val"][first_diff] - pc_trace["pc_top2_val"][first_diff],
                "dev_top1_id": dev_t1,
                "dev_top2_id": dev_t2,
                "dev_gap": dev_trace["pc_top1_val"][first_diff] - dev_trace["pc_top2_val"][first_diff],
                "top1_swapped": (pc_t1 == dev_t2 and pc_t2 == dev_t1),
            }

    return {
        "passed": not failures,
        "failures": failures,
        "prompt_len": len(pc_trace["prompt_tokens"]),
        "pc_gen_len": len(pc_trace["gen_tokens"]),
        "dev_gen_len": len(dev_trace["gen_tokens"]),
        "first_diff": diff_info,
    }


def parse_verify_jsonl(path: Path | str) -> dict[int, dict[str, dict[str, Any]]]:
    """Parse `siren-cli teacher-check --verify` JSONL output into `{sent: {stage: record}}`.

    Supports both:
      - Bare `siren-cli teacher-check` output (single run or concatenated runs separated
        by `"stage": "summary"` or repeated stage names; sentences auto-numbered 0, 1, ...).
      - Wrapper-delimited streams with explicit `{"sent_begin": true, "sent": N}` lines.
    """
    sents: dict[int, dict[str, dict[str, Any]]] = {}
    current_sent: int | None = None
    next_auto_sent = 0
    saw_summary = False

    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("sent_begin"):
                current_sent = int(rec["sent"])
                next_auto_sent = max(next_auto_sent, current_sent + 1)
                sents[current_sent] = {}
                saw_summary = False
            elif rec.get("teacher_check"):
                stage = rec.get("stage")
                if not isinstance(stage, str):
                    continue
                if (
                    current_sent is None
                    or saw_summary
                    or stage in sents.get(current_sent, {})
                ):
                    current_sent = next_auto_sent
                    next_auto_sent += 1
                    sents[current_sent] = {}
                    saw_summary = False
                sents[current_sent][stage] = rec
                if stage == "summary":
                    saw_summary = True
    return sents


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _check_max(
    failures: list[str],
    prefix: str,
    stage: dict[str, Any],
    field: str,
    limit: float,
) -> None:
    val = stage.get(field)
    if not _is_finite_num(val):
        failures.append(f"{prefix}.{field} missing or non-finite ({val!r})")
        return
    if float(val) > limit:
        failures.append(f"{prefix}.{field}={float(val):.6e} > limit {limit:.6e}")


def _check_min(
    failures: list[str],
    prefix: str,
    stage: dict[str, Any],
    field: str,
    limit: float,
) -> None:
    val = stage.get(field)
    if not _is_finite_num(val):
        failures.append(f"{prefix}.{field} missing or non-finite ({val!r})")
        return
    if float(val) < limit:
        failures.append(f"{prefix}.{field}={float(val):.6f} < limit {limit:.6f}")


def _check_audio_snr_min(
    failures: list[str],
    prefix: str,
    stage: dict[str, Any],
    min_snr_db: float,
) -> None:
    """Check `snr_db >= min_snr_db`, accepting JSON `null` ONLY for bit-exact zero error.

    Rust's `compare_vecs` returns `f64::INFINITY` when `sum_sq_err == 0.0`, which
    `fmt_f64` serializes as JSON `null`. Accept `snr_db is None` iff both `rmse == 0.0`
    and `max_abs_err == 0.0`; otherwise fail so NaN/missing SNR is still caught.
    """
    val = stage.get("snr_db")
    if val is None:
        rmse = stage.get("rmse")
        max_abs = stage.get("max_abs_err")
        if _is_finite_num(rmse) and _is_finite_num(max_abs) and float(rmse) == 0.0 and float(max_abs) == 0.0:
            return
        failures.append(
            f"{prefix}.snr_db is null while error is non-zero (rmse={rmse!r}, max_abs_err={max_abs!r})"
        )
        return
    _check_min(failures, prefix, stage, "snr_db", min_snr_db)


def check_fp32_parity_ratio(
    dev_rmse: float,
    pc_rmse: float,
    *,
    max_ratio: float = 1.25,
) -> tuple[bool, float]:
    """Check that device-to-FP32 RMSE stays within `max_ratio` of PC-to-FP32 RMSE."""
    if (
        not math.isfinite(dev_rmse)
        or not math.isfinite(pc_rmse)
        or dev_rmse < 0.0
        or pc_rmse <= 0.0
    ):
        return False, float("nan")
    ratio = dev_rmse / pc_rmse
    return ratio <= max_ratio, ratio


def check_phonon_verify(
    sents: dict[int, dict[str, dict[str, Any]]],
    *,
    limits: dict[str, Any] = PHONON_LIMITS,
) -> dict[str, Any]:
    """Validate Phonon teacher-forced stage metrics against nudge-derived limits."""
    failures: list[str] = []
    if not sents:
        return {"family": "phonon", "passed": False, "sents": 0, "failures": ["no sentences found"]}

    for sent_idx in sorted(sents):
        stages = sents[sent_idx]
        summary = stages.get("summary", {})
        n_steps_gen = summary.get("n_steps_gen")
        require_step0 = not (isinstance(n_steps_gen, int) and not isinstance(n_steps_gen, bool) and n_steps_gen <= 1)

        req_stages = list(PHONON_BASE_REQUIRED_STAGES)
        if require_step0:
            req_stages.append("step0_layer_0")

        missing = [s for s in req_stages if s not in stages]
        if missing:
            failures.append(f"s{sent_idx}: missing required stages: {', '.join(missing)}")
            continue

        vp = stages["voice_proj"]
        _check_max(failures, f"s{sent_idx}.voice_proj", vp, "max_abs_err", limits["voice_proj_max_abs"])
        _check_max(failures, f"s{sent_idx}.voice_proj", vp, "rmse", limits["voice_proj_rmse"])

        # Validate all emitted prefill_layer_* and step0_layer_* stages.
        for stage_name, rec in sorted(stages.items()):
            m_layer = _LAYER_STAGE_RE.match(stage_name)
            if m_layer is not None:
                layer_idx = int(m_layer.group(2))
                if layer_idx == 0:
                    _check_max(failures, f"s{sent_idx}.{stage_name}", rec, "rmse", limits["layer0_rmse"])
                    _check_max(
                        failures, f"s{sent_idx}.{stage_name}", rec, "max_abs_err", limits["layer0_max_abs"]
                    )
                    _check_min(failures, f"s{sent_idx}.{stage_name}", rec, "cosine", limits["layer0_min_cos"])
                else:
                    _check_max(failures, f"s{sent_idx}.{stage_name}", rec, "rmse", limits["mid_layer_rmse"])
                    _check_min(
                        failures, f"s{sent_idx}.{stage_name}", rec, "cosine", limits["mid_layer_min_cos"]
                    )
            elif _MIMI_LAYER_STAGE_RE.match(stage_name):
                _check_max(failures, f"s{sent_idx}.{stage_name}", rec, "rmse", limits["mimi_layer_rmse"])
                _check_max(
                    failures, f"s{sent_idx}.{stage_name}", rec, "max_abs_err", limits["mimi_layer_max_abs"]
                )
                _check_min(
                    failures, f"s{sent_idx}.{stage_name}", rec, "cosine", limits["mimi_layer_min_cos"]
                )

        bh = stages["backbone_h"]
        _check_max(failures, f"s{sent_idx}.backbone_h", bh, "rmse", limits["backbone_h_rmse"])
        _check_min(failures, f"s{sent_idx}.backbone_h", bh, "cosine", limits["backbone_h_min_cos"])

        eos = stages["eos_scores"]
        _check_max(failures, f"s{sent_idx}.eos_scores", eos, "max_abs_err", limits["eos_max_abs"])
        min_margin = eos.get("min_eos_margin")
        eos_match = eos.get("eos_step_match")
        if not _is_finite_num(min_margin):
            failures.append(f"s{sent_idx}.eos_scores.min_eos_margin missing or non-finite ({min_margin!r})")
        elif not isinstance(eos_match, bool):
            failures.append(f"s{sent_idx}.eos_scores.eos_step_match missing or non-bool ({eos_match!r})")
        elif float(min_margin) > limits["eos_margin_require_match"] and not eos_match:
            failures.append(
                f"s{sent_idx}.eos_scores: eos_step_match={eos_match!r} "
                f"despite large min_eos_margin={float(min_margin):.3f}"
            )

        fl = stages["flow_latents"]
        _check_max(failures, f"s{sent_idx}.flow_latents", fl, "rmse", limits["flow_rmse"])
        _check_max(failures, f"s{sent_idx}.flow_latents", fl, "max_abs_err", limits["flow_max_abs"])
        _check_min(failures, f"s{sent_idx}.flow_latents", fl, "cosine", limits["flow_min_cos"])

        mi = stages["mimi_audio"]
        _check_audio_snr_min(failures, f"s{sent_idx}.mimi_audio", mi, limits["mimi_min_snr_db"])
        _check_min(failures, f"s{sent_idx}.mimi_audio", mi, "cosine", limits["mimi_min_cos"])
        _check_max(failures, f"s{sent_idx}.mimi_audio", mi, "max_abs_err", limits["mimi_max_abs"])

    return {
        "family": "phonon",
        "passed": not failures,
        "sents": len(sents),
        "failures": failures,
    }


def check_soprano_verify(
    sents: dict[int, dict[str, dict[str, Any]]],
    *,
    limits: dict[str, Any] = SOPRANO_LIMITS,
) -> dict[str, Any]:
    """Validate Soprano teacher-forced stage metrics against nudge-derived limits."""
    failures: list[str] = []
    if not sents:
        return {"family": "soprano", "passed": False, "sents": 0, "failures": ["no sentences found"]}

    total_steps_all = 0
    total_flips_all = 0
    max_flip_margin_all = 0.0

    for sent_idx in sorted(sents):
        stages = sents[sent_idx]
        summary = stages.get("summary", {})
        s_steps = summary.get("total_steps")
        s_hid = summary.get("n_hid")
        require_step0 = not (isinstance(s_steps, int) and not isinstance(s_steps, bool) and s_steps <= 1)
        require_lm_hid = not (isinstance(s_hid, int) and not isinstance(s_hid, bool) and s_hid == 0)

        req_stages = list(SOPRANO_BASE_REQUIRED_STAGES)
        if require_step0:
            req_stages.extend(("step0_layer_0", "step0_layer_16"))
        if require_lm_hid:
            req_stages.append("lm_hidden")

        missing = [s for s in req_stages if s not in stages]
        if missing:
            failures.append(f"s{sent_idx}: missing required stages: {', '.join(missing)}")
            continue

        # Validate ALL emitted prefill_layer_* and step0_layer_* stages.
        for stage_name, rec in sorted(stages.items()):
            m_layer = _LAYER_STAGE_RE.match(stage_name)
            if m_layer is None:
                continue
            layer_idx = int(m_layer.group(2))
            if layer_idx == 0:
                _check_max(failures, f"s{sent_idx}.{stage_name}", rec, "rmse", limits["layer0_rmse"])
                _check_max(
                    failures, f"s{sent_idx}.{stage_name}", rec, "max_abs_err", limits["layer0_max_abs"]
                )
                _check_min(failures, f"s{sent_idx}.{stage_name}", rec, "cosine", limits["layer0_min_cos"])
            else:
                rmse_lim = limits["layer16_rmse"] if layer_idx == 16 else limits["mid_layer_rmse"]
                cos_lim = limits["layer16_min_cos"] if layer_idx == 16 else limits["mid_layer_min_cos"]
                _check_max(failures, f"s{sent_idx}.{stage_name}", rec, "rmse", rmse_lim)
                _check_min(failures, f"s{sent_idx}.{stage_name}", rec, "cosine", cos_lim)

        s0l = stages["step0_logits"]
        _check_max(failures, f"s{sent_idx}.step0_logits", s0l, "rmse", limits["step0_logits_rmse"])
        _check_max(
            failures, f"s{sent_idx}.step0_logits", s0l, "max_abs_err", limits["step0_logits_max_abs"]
        )
        _check_min(
            failures, f"s{sent_idx}.step0_logits", s0l, "cosine", limits["step0_logits_min_cos"]
        )

        if "lm_hidden" in stages:
            lh = stages["lm_hidden"]
            _check_max(failures, f"s{sent_idx}.lm_hidden", lh, "rmse", limits["lm_hidden_rmse"])
            _check_min(failures, f"s{sent_idx}.lm_hidden", lh, "cosine", limits["lm_hidden_min_cos"])

        lt = stages["lm_teacher_forced"]
        _check_max(
            failures,
            f"s{sent_idx}.lm_teacher_forced",
            lt,
            "max_top1_val_err",
            limits["lm_max_top1_val_err"],
        )
        total_steps = lt.get("total_steps")
        flips_count = lt.get("flips_count")
        argmax_matches = lt.get("argmax_matches")
        flips = lt.get("flips")
        if (
            not isinstance(total_steps, int)
            or isinstance(total_steps, bool)
            or total_steps <= 0
            or not isinstance(flips_count, int)
            or isinstance(flips_count, bool)
            or flips_count < 0
            or not isinstance(argmax_matches, int)
            or isinstance(argmax_matches, bool)
            or not isinstance(flips, list)
        ):
            failures.append(f"s{sent_idx}.lm_teacher_forced: malformed step/flip counters")
        else:
            expected_reported = min(flips_count, SOPRANO_MAX_REPORTED_FLIPS)
            if len(flips) != expected_reported:
                failures.append(
                    f"s{sent_idx}.lm_teacher_forced: len(flips)={len(flips)} != "
                    f"min(flips_count={flips_count}, {SOPRANO_MAX_REPORTED_FLIPS})"
                )
            if argmax_matches + flips_count != total_steps:
                failures.append(
                    f"s{sent_idx}.lm_teacher_forced: argmax_matches({argmax_matches}) + "
                    f"flips_count({flips_count}) != total_steps({total_steps})"
                )
            total_steps_all += total_steps
            total_flips_all += flips_count
            for flip in flips:
                margin = flip.get("pc_margin") if isinstance(flip, dict) else None
                if not _is_finite_num(margin):
                    failures.append(
                        f"s{sent_idx}.lm_teacher_forced: non-finite flip pc_margin ({margin!r})"
                    )
                    continue
                m_val = float(margin)
                max_flip_margin_all = max(max_flip_margin_all, m_val)
                if m_val > limits["lm_max_flip_pc_margin"]:
                    failures.append(
                        f"s{sent_idx}.lm_teacher_forced: step {flip.get('step')} flipped at "
                        f"pc_margin={m_val:.6e} > limit {limits['lm_max_flip_pc_margin']:.6e}"
                    )

        vo = stages["vocos_audio"]
        _check_audio_snr_min(failures, f"s{sent_idx}.vocos_audio", vo, limits["vocos_min_snr_db"])
        _check_min(failures, f"s{sent_idx}.vocos_audio", vo, "cosine", limits["vocos_min_cos"])
        _check_max(failures, f"s{sent_idx}.vocos_audio", vo, "max_abs_err", limits["vocos_max_abs"])

    flip_rate = (total_flips_all / total_steps_all) if total_steps_all > 0 else 1.0
    if total_steps_all > 0 and flip_rate > limits["lm_max_flip_rate"]:
        failures.append(
            f"aggregate flip_rate={flip_rate:.4f} ({total_flips_all}/{total_steps_all}) "
            f"> limit {limits['lm_max_flip_rate']:.4f}"
        )

    return {
        "family": "soprano",
        "passed": not failures,
        "sents": len(sents),
        "total_steps": total_steps_all,
        "total_flips": total_flips_all,
        "flip_rate": flip_rate,
        "max_flip_pc_margin": max_flip_margin_all,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Siren teacher-forced cross-ISA stage metrics and binary traces."
    )
    parser.add_argument("--family", required=True, choices=("phonon", "soprano"))
    parser.add_argument("--verify-jsonl", required=True, type=Path)
    parser.add_argument("--pc-trace-dir", type=Path, default=None)
    parser.add_argument("--dev-trace-dir", type=Path, default=None)
    parser.add_argument("--sents", type=int, default=4)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    sents = parse_verify_jsonl(args.verify_jsonl)
    if args.family == "phonon":
        report = check_phonon_verify(sents)
    else:
        report = check_soprano_verify(sents)

    trace_checks: list[dict[str, Any]] = []
    if args.pc_trace_dir is not None and args.dev_trace_dir is not None:
        for s in range(args.sents):
            pc_p = args.pc_trace_dir / f"pc_{args.family}_s{s}.trace"
            dev_p = args.dev_trace_dir / f"phone_{args.family}_s{s}.trace"
            if not pc_p.is_file() or not dev_p.is_file():
                msg = f"s{s}: missing trace pair ({pc_p.name} / {dev_p.name})"
                report["failures"].append(msg)
                report["passed"] = False
                continue
            try:
                if args.family == "phonon":
                    res = check_trace_pair_phonon(read_phonon_trace(pc_p), read_phonon_trace(dev_p))
                else:
                    res = check_trace_pair_soprano(
                        read_soprano_trace(pc_p), read_soprano_trace(dev_p)
                    )
            except TraceFormatError as exc:
                res = {"passed": False, "failures": [str(exc)]}
            res["sent"] = s
            trace_checks.append(res)
            if not res["passed"]:
                for f in res["failures"]:
                    report["failures"].append(f"trace s{s}: {f}")
                report["passed"] = False

    if trace_checks:
        report["trace_checks"] = trace_checks

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"teacher_check[{args.family}]: {status} "
        f"(sents={report['sents']}, failures={len(report['failures'])})"
    )
    for fail in report["failures"]:
        print(f"  FAIL: {fail}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
