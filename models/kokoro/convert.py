#!/usr/bin/env python3
"""Deterministic Kokoro-82M GGUF converter for siren (pure Python stdlib).

Merges the pinned upstream backbone and multimodal projector archives into a
single clean GGUF v3 file containing:
  - Allowlisted architecture, siren provenance, and tokenizer symbol metadata
  - All backbone weights (original raw bytes and tensor types)
  - All non-voice projector/decoder weights (original raw bytes and types)
  - Only the 28 English voice tensors, verified as F32 [256, 510]

Drops all pronunciation dictionaries, chat templates, base-model metadata, and
non-English voices.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

SOURCE_REVISION = "ed4a98eab163"
EXPECTED_BACKBONE_SHA256 = (
    "be19298184f1a2577eb20e4689f1e2b315cbf474c39e113f192991fef3c85c6e"
)
EXPECTED_MMPROJ_SHA256 = (
    "071d20f53b7c5d64b08a24bff5dfb77c2ea0df843a7c6c2356998a735ec6929d"
)

EXPECTED_VOCAB_SIZE = 178
EXPECTED_VOICE_DIMS = (256, 510)
EXPECTED_VOICE_DTYPE = 0  # F32
EXPECTED_SAMPLE_RATE = 24000
EXPECTED_BACKBONE_TENSORS = 22
EXPECTED_MMPROJ_NON_VOICE_TENSORS = 422

DEFAULT_BACKBONE_REL = Path(".local/scratch/tts-base/timings/models/Kokoro-82M-F32.gguf")
DEFAULT_MMPROJ_REL = Path(
    ".local/scratch/tts-base/timings/models/mmproj-Kokoro-82M-F16.gguf"
)
DEFAULT_OUT_REL = Path(".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf")

ENGLISH_VOICES: tuple[str, ...] = (
    # US female (11)
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    # US male (9)
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    # UK female (4)
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    # UK male (4)
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
)
ENGLISH_VOICE_SET = frozenset(ENGLISH_VOICES)

# GGUF metadata value type IDs
T_U8 = 0
T_I8 = 1
T_U16 = 2
T_I16 = 3
T_U32 = 4
T_I32 = 5
T_F32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9
T_U64 = 10
T_I64 = 11
T_F64 = 12

SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    T_U8: ("<B", 1),
    T_I8: ("<b", 1),
    T_U16: ("<H", 2),
    T_I16: ("<h", 2),
    T_U32: ("<I", 4),
    T_I32: ("<i", 4),
    T_F32: ("<f", 4),
    T_BOOL: ("<B", 1),
    T_U64: ("<Q", 8),
    T_I64: ("<q", 8),
    T_F64: ("<d", 8),
}

# GGUF tensor dtype -> (elements_per_block, bytes_per_block)
TENSOR_BLOCK_LAYOUT: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    20: (32, 18),  # IQ4_NL
    23: (256, 136),  # IQ4_XS
    30: (1, 2),  # BF16
}

COPY_CHUNK_BYTES = 1024 * 1024


class ConvertError(Exception):
    """Raised when validation or conversion fails."""


@dataclass(frozen=True)
class RawKv:
    """GGUF metadata value keeping exact serialized payload bytes."""

    type_id: int
    raw_bytes: bytes
    elem_type: int | None = None
    count: int | None = None


@dataclass(frozen=True)
class TensorEntry:
    name: str
    dims: tuple[int, ...]
    dtype: int
    offset: int  # relative to source data section start
    nbytes: int


@dataclass(frozen=True)
class GgufReaderInfo:
    version: int
    alignment: int
    data_offset: int
    file_size: int
    kv: dict[str, RawKv]
    tensors: dict[str, TensorEntry]


def align_up(offset: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ConvertError(f"invalid alignment: {alignment}")
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def tensor_nbytes(dtype: int, dims: tuple[int, ...]) -> int:
    if not dims:
        return 0
    layout = TENSOR_BLOCK_LAYOUT.get(dtype)
    if layout is None:
        raise ConvertError(f"unsupported tensor dtype id: {dtype}")
    block_elems, block_bytes = layout
    ne0 = dims[0]
    if ne0 < 0 or ne0 % block_elems != 0:
        raise ConvertError(
            f"dimension ne0={ne0} not divisible by block size {block_elems} for dtype {dtype}"
        )
    row_bytes = (ne0 // block_elems) * block_bytes
    rows = 1
    for d in dims[1:]:
        if d < 0:
            raise ConvertError(f"negative tensor dimension: {d}")
        rows *= d
    return row_bytes * rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ConvertError(f"unexpected EOF (wanted {n} bytes, got {len(data)})")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_string_raw(f: BinaryIO) -> tuple[bytes, str]:
    len_bytes = _read_exact(f, 8)
    length = struct.unpack("<Q", len_bytes)[0]
    str_bytes = _read_exact(f, length)
    try:
        text = str_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConvertError(f"invalid UTF-8 string in GGUF: {exc}") from exc
    return len_bytes + str_bytes, text


def _read_value_raw(f: BinaryIO, type_id: int, depth: int = 0) -> RawKv:
    if depth > 16:
        raise ConvertError("nested array depth exceeded")
    if type_id in SCALAR_FORMATS:
        _, size = SCALAR_FORMATS[type_id]
        raw = _read_exact(f, size)
        return RawKv(type_id=type_id, raw_bytes=raw)
    if type_id == T_STRING:
        raw, _ = _read_string_raw(f)
        return RawKv(type_id=T_STRING, raw_bytes=raw)
    if type_id == T_ARRAY:
        hdr = _read_exact(f, 12)
        elem_type, count = struct.unpack("<IQ", hdr)
        parts = [hdr]
        if elem_type in SCALAR_FORMATS:
            _, size = SCALAR_FORMATS[elem_type]
            parts.append(_read_exact(f, count * size))
        elif elem_type == T_STRING:
            for _ in range(count):
                raw, _ = _read_string_raw(f)
                parts.append(raw)
        elif elem_type == T_ARRAY:
            for _ in range(count):
                nested = _read_value_raw(f, T_ARRAY, depth + 1)
                parts.append(nested.raw_bytes)
        else:
            raise ConvertError(f"unknown array element type id: {elem_type}")
        return RawKv(
            type_id=T_ARRAY,
            raw_bytes=b"".join(parts),
            elem_type=elem_type,
            count=count,
        )
    raise ConvertError(f"unknown metadata value type id: {type_id}")


def decode_kv_string(kv: RawKv, key: str) -> str:
    if kv.type_id != T_STRING:
        raise ConvertError(f"metadata key '{key}' is not a string (type {kv.type_id})")
    length = struct.unpack("<Q", kv.raw_bytes[:8])[0]
    return kv.raw_bytes[8 : 8 + length].decode("utf-8")


def decode_kv_u32(kv: RawKv, key: str) -> int:
    if kv.type_id != T_U32:
        raise ConvertError(f"metadata key '{key}' is not u32 (type {kv.type_id})")
    return struct.unpack("<I", kv.raw_bytes)[0]


def decode_kv_f32(kv: RawKv, key: str) -> float:
    if kv.type_id != T_F32:
        raise ConvertError(f"metadata key '{key}' is not f32 (type {kv.type_id})")
    return struct.unpack("<f", kv.raw_bytes)[0]


def decode_kv_string_array(kv: RawKv, key: str) -> list[str]:
    if kv.type_id != T_ARRAY or kv.elem_type != T_STRING or kv.count is None:
        raise ConvertError(f"metadata key '{key}' is not a string array")
    pos = 12
    out: list[str] = []
    for _ in range(kv.count):
        length = struct.unpack("<Q", kv.raw_bytes[pos : pos + 8])[0]
        pos += 8
        out.append(kv.raw_bytes[pos : pos + length].decode("utf-8"))
        pos += length
    return out


def encode_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def encode_u32(value: int) -> RawKv:
    return RawKv(type_id=T_U32, raw_bytes=struct.pack("<I", value))


def encode_f32(value: float) -> RawKv:
    return RawKv(type_id=T_F32, raw_bytes=struct.pack("<f", value))


def encode_str(value: str) -> RawKv:
    return RawKv(type_id=T_STRING, raw_bytes=encode_string(value))


def encode_str_array(values: list[str] | tuple[str, ...]) -> RawKv:
    header = struct.pack("<IQ", T_STRING, len(values))
    payload = header + b"".join(encode_string(v) for v in values)
    return RawKv(
        type_id=T_ARRAY,
        raw_bytes=payload,
        elem_type=T_STRING,
        count=len(values),
    )


def encode_f32_array(values: list[float] | tuple[float, ...]) -> RawKv:
    header = struct.pack("<IQ", T_F32, len(values))
    payload = header + struct.pack(f"<{len(values)}f", *values)
    return RawKv(
        type_id=T_ARRAY,
        raw_bytes=payload,
        elem_type=T_F32,
        count=len(values),
    )


def encode_i32_array(values: list[int] | tuple[int, ...]) -> RawKv:
    header = struct.pack("<IQ", T_I32, len(values))
    payload = header + struct.pack(f"<{len(values)}i", *values)
    return RawKv(
        type_id=T_ARRAY,
        raw_bytes=payload,
        elem_type=T_I32,
        count=len(values),
    )


def read_gguf_info(path: Path) -> GgufReaderInfo:
    if not path.is_file():
        raise ConvertError(f"file not found: {path}")
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ConvertError(f"{path}: bad magic {magic!r}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ConvertError(f"{path}: unsupported GGUF version {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        kv: dict[str, RawKv] = {}
        for _ in range(n_kv):
            _, key = _read_string_raw(f)
            type_id = _read_u32(f)
            val = _read_value_raw(f, type_id)
            if key in kv:
                raise ConvertError(f"{path}: duplicate metadata key '{key}'")
            kv[key] = val

        tensors: dict[str, TensorEntry] = {}
        for _ in range(n_tensors):
            _, name = _read_string_raw(f)
            if not name:
                raise ConvertError(f"{path}: empty tensor name")
            if name in tensors:
                raise ConvertError(f"{path}: duplicate tensor name '{name}'")
            n_dims = _read_u32(f)
            dims = tuple(_read_u64(f) for _ in range(n_dims))
            dtype = _read_u32(f)
            offset = _read_u64(f)
            nbytes = tensor_nbytes(dtype, dims)
            tensors[name] = TensorEntry(
                name=name, dims=dims, dtype=dtype, offset=offset, nbytes=nbytes
            )

        alignment = GGUF_ALIGNMENT
        if "general.alignment" in kv:
            alignment = decode_kv_u32(kv["general.alignment"], "general.alignment")
            if alignment == 0 or (alignment & (alignment - 1)) != 0:
                raise ConvertError(f"{path}: invalid alignment {alignment}")

        data_offset = align_up(f.tell(), alignment)
        for entry in tensors.values():
            end = data_offset + entry.offset + entry.nbytes
            if end > file_size:
                raise ConvertError(
                    f"{path}: tensor '{entry.name}' ends at {end} past file size {file_size}"
                )

    return GgufReaderInfo(
        version=version,
        alignment=alignment,
        data_offset=data_offset,
        file_size=file_size,
        kv=kv,
        tensors=tensors,
    )


def _find_tokenizer_key(kv: dict[str, RawKv], suffix: str) -> str:
    needle = f".{suffix}"
    matches = [
        k
        for k in sorted(kv)
        if k.startswith("tokenizer.")
        and not k.startswith("tokenizer.tts_")
        and not k.startswith("tokenizer.chat_template")
        and k.endswith(needle)
    ]
    if len(matches) != 1:
        raise ConvertError(
            f"expected exactly 1 tokenizer metadata key ending in '{needle}', found {matches}"
        )
    return matches[0]


def _require_kv(kv: dict[str, RawKv], key: str, expected_type: int) -> RawKv:
    val = kv.get(key)
    if val is None:
        raise ConvertError(f"missing required metadata key '{key}'")
    if val.type_id != expected_type:
        raise ConvertError(
            f"metadata key '{key}' has type {val.type_id}, expected {expected_type}"
        )
    return val


def _copy_range(src: BinaryIO, dst: BinaryIO, start: int, length: int) -> None:
    src.seek(start)
    remaining = length
    while remaining > 0:
        to_read = min(remaining, COPY_CHUNK_BYTES)
        chunk = src.read(to_read)
        if len(chunk) != to_read:
            raise ConvertError(
                f"short read copying tensor data (wanted {to_read}, got {len(chunk)})"
            )
        dst.write(chunk)
        remaining -= to_read


def _build_metadata(
    backbone: GgufReaderInfo,
    mmproj: GgufReaderInfo,
    revision: str,
    backbone_sha256: str,
    mmproj_sha256: str,
) -> list[tuple[str, RawKv]]:
    tok_tokens = backbone.kv[_find_tokenizer_key(backbone.kv, "tokens")]
    tok_scores = backbone.kv[_find_tokenizer_key(backbone.kv, "scores")]
    tok_types = backbone.kv[_find_tokenizer_key(backbone.kv, "token_type")]
    tok_bos = backbone.kv[_find_tokenizer_key(backbone.kv, "bos_token_id")]
    tok_eos = backbone.kv[_find_tokenizer_key(backbone.kv, "eos_token_id")]
    tok_pad = backbone.kv[_find_tokenizer_key(backbone.kv, "padding_token_id")]

    if (
        tok_tokens.type_id != T_ARRAY
        or tok_tokens.elem_type != T_STRING
        or tok_tokens.count != EXPECTED_VOCAB_SIZE
    ):
        raise ConvertError(
            f"tokenizer tokens must be string array of length {EXPECTED_VOCAB_SIZE}, "
            f"got elem_type={tok_tokens.elem_type} count={tok_tokens.count}"
        )
    if (
        tok_scores.type_id != T_ARRAY
        or tok_scores.elem_type != T_F32
        or tok_scores.count != EXPECTED_VOCAB_SIZE
    ):
        raise ConvertError(
            f"tokenizer scores must be f32 array of length {EXPECTED_VOCAB_SIZE}, "
            f"got elem_type={tok_scores.elem_type} count={tok_scores.count}"
        )
    if (
        tok_types.type_id != T_ARRAY
        or tok_types.elem_type != T_I32
        or tok_types.count != EXPECTED_VOCAB_SIZE
    ):
        raise ConvertError(
            f"tokenizer token_type must be i32 array of length {EXPECTED_VOCAB_SIZE}, "
            f"got elem_type={tok_types.elem_type} count={tok_types.count}"
        )
    if tok_bos.type_id != T_U32 or tok_eos.type_id != T_U32 or tok_pad.type_id != T_U32:
        raise ConvertError("tokenizer bos/eos/padding token IDs must be u32")

    default_voice = "af_heart"
    if "clip.gen.audio.default_voice" in mmproj.kv:
        default_voice = decode_kv_string(
            mmproj.kv["clip.gen.audio.default_voice"], "clip.gen.audio.default_voice"
        )
    if default_voice not in ENGLISH_VOICE_SET:
        raise ConvertError(
            f"default voice '{default_voice}' is not in the 28 English voices"
        )

    sample_rate = EXPECTED_SAMPLE_RATE
    if "kokoro.sample_rate" in backbone.kv:
        sample_rate = decode_kv_u32(backbone.kv["kokoro.sample_rate"], "kokoro.sample_rate")

    # Explicit allowlist in deterministic order.
    kv_list: list[tuple[str, RawKv]] = [
        ("general.architecture", encode_str("kokoro")),
        ("general.name", encode_str("Kokoro-82M")),
        ("general.license", encode_str("apache-2.0")),
        ("general.alignment", encode_u32(GGUF_ALIGNMENT)),
        ("siren.format_version", encode_u32(1)),
        ("siren.family", encode_str("kokoro")),
        ("siren.source.revision", encode_str(revision)),
        ("siren.source.backbone_sha256", encode_str(backbone_sha256)),
        ("siren.source.mmproj_sha256", encode_str(mmproj_sha256)),
        ("kokoro.block_count", _require_kv(backbone.kv, "kokoro.block_count", T_U32)),
        (
            "kokoro.context_length",
            _require_kv(backbone.kv, "kokoro.context_length", T_U32),
        ),
        (
            "kokoro.embedding_length",
            _require_kv(backbone.kv, "kokoro.embedding_length", T_U32),
        ),
        (
            "kokoro.feed_forward_length",
            _require_kv(backbone.kv, "kokoro.feed_forward_length", T_U32),
        ),
        (
            "kokoro.attention.head_count",
            _require_kv(backbone.kv, "kokoro.attention.head_count", T_U32),
        ),
        (
            "kokoro.attention.layer_norm_epsilon",
            _require_kv(backbone.kv, "kokoro.attention.layer_norm_epsilon", T_F32),
        ),
        ("kokoro.sample_rate", encode_u32(sample_rate)),
        ("kokoro.default_voice", encode_str(default_voice)),
        ("kokoro.voices", encode_str_array(ENGLISH_VOICES)),
        ("tokenizer.tokens", tok_tokens),
        ("tokenizer.scores", tok_scores),
        ("tokenizer.token_type", tok_types),
        ("tokenizer.bos_token_id", tok_bos),
        ("tokenizer.eos_token_id", tok_eos),
        ("tokenizer.padding_token_id", tok_pad),
    ]

    for key, _ in kv_list:
        low = key.lower()
        if "tts_dict" in low or "chat_template" in low or "base_model" in low:
            raise ConvertError(f"forbidden metadata key in output: '{key}'")

    return kv_list


def convert_files(
    backbone_path: Path,
    mmproj_path: Path,
    out_path: Path,
    *,
    expected_backbone_sha256: str = EXPECTED_BACKBONE_SHA256,
    expected_mmproj_sha256: str = EXPECTED_MMPROJ_SHA256,
    revision: str = SOURCE_REVISION,
    strict_counts: bool = True,
) -> tuple[int, str, int, int]:
    """Convert backbone + mmproj GGUFs into one clean siren GGUF.

    Returns (out_size_bytes, out_sha256, tensor_count, kv_count).
    """
    if not backbone_path.is_file():
        raise ConvertError(f"backbone file not found: {backbone_path}")
    if not mmproj_path.is_file():
        raise ConvertError(f"mmproj file not found: {mmproj_path}")

    actual_bb_sha = sha256_file(backbone_path)
    if actual_bb_sha != expected_backbone_sha256:
        raise ConvertError(
            f"backbone SHA-256 mismatch for {backbone_path}: "
            f"expected {expected_backbone_sha256}, got {actual_bb_sha}"
        )

    actual_mm_sha = sha256_file(mmproj_path)
    if actual_mm_sha != expected_mmproj_sha256:
        raise ConvertError(
            f"mmproj SHA-256 mismatch for {mmproj_path}: "
            f"expected {expected_mmproj_sha256}, got {actual_mm_sha}"
        )

    backbone = read_gguf_info(backbone_path)
    mmproj = read_gguf_info(mmproj_path)

    kv_list = _build_metadata(
        backbone=backbone,
        mmproj=mmproj,
        revision=revision,
        backbone_sha256=actual_bb_sha,
        mmproj_sha256=actual_mm_sha,
    )

    bb_entries = [backbone.tensors[name] for name in sorted(backbone.tensors)]
    mm_non_voice_entries = [
        mmproj.tensors[name]
        for name in sorted(mmproj.tensors)
        if not name.startswith("voice.")
    ]

    voice_entries: list[TensorEntry] = []
    for voice_id in ENGLISH_VOICES:
        tname = f"voice.{voice_id}"
        entry = mmproj.tensors.get(tname)
        if entry is None:
            raise ConvertError(f"missing required English voice tensor '{tname}'")
        if entry.dims != EXPECTED_VOICE_DIMS:
            raise ConvertError(
                f"voice tensor '{tname}' has dims {list(entry.dims)}, "
                f"expected {list(EXPECTED_VOICE_DIMS)}"
            )
        if entry.dtype != EXPECTED_VOICE_DTYPE:
            raise ConvertError(
                f"voice tensor '{tname}' has dtype {entry.dtype}, "
                f"expected F32 ({EXPECTED_VOICE_DTYPE})"
            )
        voice_entries.append(entry)

    if strict_counts:
        if len(bb_entries) != EXPECTED_BACKBONE_TENSORS:
            raise ConvertError(
                f"expected {EXPECTED_BACKBONE_TENSORS} backbone tensors, found {len(bb_entries)}"
            )
        if len(mm_non_voice_entries) != EXPECTED_MMPROJ_NON_VOICE_TENSORS:
            raise ConvertError(
                f"expected {EXPECTED_MMPROJ_NON_VOICE_TENSORS} non-voice mmproj tensors, "
                f"found {len(mm_non_voice_entries)}"
            )

    # Tuple: (source_tag, TensorEntry)
    plan: list[tuple[str, TensorEntry]] = (
        [("bb", e) for e in bb_entries]
        + [("mm", e) for e in mm_non_voice_entries]
        + [("mm", e) for e in voice_entries]
    )

    seen_names: set[str] = set()
    for _, entry in plan:
        if entry.name in seen_names:
            raise ConvertError(f"duplicate tensor name across sources: '{entry.name}'")
        seen_names.add(entry.name)

    # Compute deterministic 32-byte-aligned relative tensor offsets.
    rel_offsets: list[int] = []
    cursor = 0
    for _, entry in plan:
        cursor = align_up(cursor, GGUF_ALIGNMENT)
        rel_offsets.append(cursor)
        cursor += entry.nbytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as dst,
            backbone_path.open("rb") as src_bb,
            mmproj_path.open("rb") as src_mm,
        ):
            dst.write(GGUF_MAGIC)
            dst.write(struct.pack("<IQQ", GGUF_VERSION, len(plan), len(kv_list)))

            for key, val in kv_list:
                dst.write(encode_string(key))
                dst.write(struct.pack("<I", val.type_id))
                dst.write(val.raw_bytes)

            for (_, entry), rel_off in zip(plan, rel_offsets):
                dst.write(encode_string(entry.name))
                dst.write(struct.pack("<I", len(entry.dims)))
                if entry.dims:
                    dst.write(struct.pack(f"<{len(entry.dims)}Q", *entry.dims))
                dst.write(struct.pack("<IQ", entry.dtype, rel_off))

            header_end = dst.tell()
            data_start = align_up(header_end, GGUF_ALIGNMENT)
            if data_start > header_end:
                dst.write(b"\x00" * (data_start - header_end))

            written_rel = 0
            for (tag, entry), rel_off in zip(plan, rel_offsets):
                if rel_off > written_rel:
                    dst.write(b"\x00" * (rel_off - written_rel))
                    written_rel = rel_off
                src_file = src_bb if tag == "bb" else src_mm
                src_data_off = backbone.data_offset if tag == "bb" else mmproj.data_offset
                _copy_range(src_file, dst, src_data_off + entry.offset, entry.nbytes)
                written_rel += entry.nbytes

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    out_size = out_path.stat().st_size
    out_sha = sha256_file(out_path)
    return out_size, out_sha, len(plan), len(kv_list)


def _write_synthetic_gguf(
    path: Path,
    kv_list: list[tuple[str, RawKv]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> str:
    """Write a small synthetic GGUF v3 file and return its SHA-256."""
    rel_offsets: list[int] = []
    cursor = 0
    for name, dims, dtype, payload in tensors:
        expected = tensor_nbytes(dtype, dims)
        assert len(payload) == expected, f"{name}: payload {len(payload)} != {expected}"
        cursor = align_up(cursor, GGUF_ALIGNMENT)
        rel_offsets.append(cursor)
        cursor += expected

    with path.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_list)))
        for key, val in kv_list:
            f.write(encode_string(key))
            f.write(struct.pack("<I", val.type_id))
            f.write(val.raw_bytes)
        for (name, dims, dtype, _), rel_off in zip(tensors, rel_offsets):
            f.write(encode_string(name))
            f.write(struct.pack("<I", len(dims)))
            if dims:
                f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", dtype, rel_off))
        pos = f.tell()
        data_start = align_up(pos, GGUF_ALIGNMENT)
        if data_start > pos:
            f.write(b"\x00" * (data_start - pos))
        written = 0
        for (_, _, _, payload), rel_off in zip(tensors, rel_offsets):
            if rel_off > written:
                f.write(b"\x00" * (rel_off - written))
                written = rel_off
            f.write(payload)
            written += len(payload)

    return sha256_file(path)


def _read_tensor_bytes(path: Path, info: GgufReaderInfo, name: str) -> bytes:
    entry = info.tensors[name]
    with path.open("rb") as f:
        f.seek(info.data_offset + entry.offset)
        return _read_exact(f, entry.nbytes)


def _assert_output_clean(
    out_path: Path,
    *,
    expected_bb_sha: str,
    expected_mm_sha: str,
    expected_tensor_count: int,
) -> GgufReaderInfo:
    info = read_gguf_info(out_path)
    if info.version != GGUF_VERSION:
        raise AssertionError(f"expected GGUF v{GGUF_VERSION}, got v{info.version}")
    if info.alignment != GGUF_ALIGNMENT:
        raise AssertionError(f"expected alignment {GGUF_ALIGNMENT}, got {info.alignment}")
    if info.data_offset % GGUF_ALIGNMENT != 0:
        raise AssertionError(f"data_offset {info.data_offset} not aligned")
    for entry in info.tensors.values():
        if entry.offset % GGUF_ALIGNMENT != 0:
            raise AssertionError(f"tensor '{entry.name}' offset {entry.offset} not aligned")

    for k in info.kv:
        low = k.lower()
        if "tts_dict" in low or "chat_template" in low or "base_model" in low:
            raise AssertionError(f"forbidden key leaked into output: {k}")

    assert decode_kv_u32(info.kv["siren.format_version"], "siren.format_version") == 1
    assert decode_kv_string(info.kv["siren.family"], "siren.family") == "kokoro"
    assert decode_kv_string(info.kv["siren.source.revision"], "siren.source.revision") == SOURCE_REVISION
    assert decode_kv_string(info.kv["siren.source.backbone_sha256"], "siren.source.backbone_sha256") == expected_bb_sha
    assert decode_kv_string(info.kv["siren.source.mmproj_sha256"], "siren.source.mmproj_sha256") == expected_mm_sha
    assert decode_kv_u32(info.kv["kokoro.sample_rate"], "kokoro.sample_rate") == EXPECTED_SAMPLE_RATE
    assert decode_kv_string(info.kv["kokoro.default_voice"], "kokoro.default_voice") == "af_heart"

    voices_meta = decode_kv_string_array(info.kv["kokoro.voices"], "kokoro.voices")
    assert voices_meta == list(ENGLISH_VOICES), "kokoro.voices mismatch"

    tokens = decode_kv_string_array(info.kv["tokenizer.tokens"], "tokenizer.tokens")
    assert len(tokens) == EXPECTED_VOCAB_SIZE
    assert info.kv["tokenizer.scores"].count == EXPECTED_VOCAB_SIZE
    assert info.kv["tokenizer.token_type"].count == EXPECTED_VOCAB_SIZE

    voice_tensors = sorted(k for k in info.tensors if k.startswith("voice."))
    assert voice_tensors == [f"voice.{v}" for v in ENGLISH_VOICES], (
        f"unexpected voice tensors: {voice_tensors}"
    )
    for vt in voice_tensors:
        entry = info.tensors[vt]
        assert entry.dims == EXPECTED_VOICE_DIMS, f"{vt}: bad dims {entry.dims}"
        assert entry.dtype == EXPECTED_VOICE_DTYPE, f"{vt}: bad dtype {entry.dtype}"

    assert len(info.tensors) == expected_tensor_count, (
        f"expected {expected_tensor_count} tensors, got {len(info.tensors)}"
    )
    return info


def _build_synthetic_backbone_kv(vocab_size: int = EXPECTED_VOCAB_SIZE) -> list[tuple[str, RawKv]]:
    tokens = ["<pad>"] + [f"t{i}" for i in range(1, vocab_size)]
    scores = [0.0] * vocab_size
    token_types = [3] + [1] * (vocab_size - 1)
    return [
        ("general.architecture", encode_str("kokoro")),
        ("general.name", encode_str("Kokoro-82M")),
        ("general.base_model.count", encode_u32(1)),
        ("kokoro.block_count", encode_u32(12)),
        ("kokoro.context_length", encode_u32(512)),
        ("kokoro.embedding_length", encode_u32(768)),
        ("kokoro.feed_forward_length", encode_u32(2048)),
        ("kokoro.attention.head_count", encode_u32(12)),
        ("kokoro.attention.layer_norm_epsilon", encode_f32(1e-12)),
        ("tokenizer.src.tokens", encode_str_array(tokens)),
        ("tokenizer.src.scores", encode_f32_array(scores)),
        ("tokenizer.src.token_type", encode_i32_array(token_types)),
        ("tokenizer.src.bos_token_id", encode_u32(0)),
        ("tokenizer.src.eos_token_id", encode_u32(0)),
        ("tokenizer.src.padding_token_id", encode_u32(0)),
        ("tokenizer.chat_template.tts", encode_str("dropped-template")),
        ("tokenizer.chat_templates", encode_str_array(["tts"])),
        ("tokenizer.tts_dicts", encode_str_array(["gold"])),
        ("tokenizer.tts_dict.gold.keys", encode_str_array(["hello"])),
        ("tokenizer.tts_dict.gold.values", encode_str_array(['"həlˈO"'])),
    ]


def _build_synthetic_mmproj_kv() -> list[tuple[str, RawKv]]:
    return [
        ("general.architecture", encode_str("clip")),
        ("general.type", encode_str("mmproj")),
        ("general.base_model.count", encode_u32(1)),
        ("clip.gen.audio.default_voice", encode_str("af_heart")),
    ]


def _expect_convert_error(label: str, fn) -> None:
    try:
        fn()
    except ConvertError:
        return
    raise AssertionError(f"expected ConvertError for {label}, but it succeeded")


def _run_self_checks(backbone_path: Path, mmproj_path: Path, check_real: bool) -> int:
    with tempfile.TemporaryDirectory(prefix="siren-kokoro-check-") as tmp:
        td = Path(tmp)
        voice_payload = struct.pack("<f", 0.25) * (256 * 510)
        bb_tensors = [
            ("token_embd.weight", (4, 2), 0, struct.pack("<8f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)),
            ("blk.0.attn_q.bias", (4,), 0, struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)),
        ]
        mm_non_voice = [
            ("a.gen.bert_enc.weight", (4, 2), 1, struct.pack("<8e", 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.25, -0.25)),
            ("a.gen.bert_enc.bias", (4,), 0, struct.pack("<4f", -0.1, -0.2, -0.3, -0.4)),
        ]
        mm_voices = [
            (f"voice.{v}", EXPECTED_VOICE_DIMS, EXPECTED_VOICE_DTYPE, voice_payload)
            for v in ENGLISH_VOICES
        ]
        extra_voice = [("voice.ef_dora", EXPECTED_VOICE_DIMS, EXPECTED_VOICE_DTYPE, voice_payload)]

        syn_bb = td / "bb.gguf"
        syn_mm = td / "mm.gguf"
        bb_sha = _write_synthetic_gguf(syn_bb, _build_synthetic_backbone_kv(), bb_tensors)
        mm_sha = _write_synthetic_gguf(
            syn_mm, _build_synthetic_mmproj_kv(), mm_non_voice + mm_voices + extra_voice
        )

        # 1. Determinism: two runs yield identical SHA-256.
        out1 = td / "out1.gguf"
        out2 = td / "out2.gguf"
        size1, sha1, nt1, nkv1 = convert_files(
            syn_bb,
            syn_mm,
            out1,
            expected_backbone_sha256=bb_sha,
            expected_mmproj_sha256=mm_sha,
            strict_counts=False,
        )
        size2, sha2, nt2, nkv2 = convert_files(
            syn_bb,
            syn_mm,
            out2,
            expected_backbone_sha256=bb_sha,
            expected_mmproj_sha256=mm_sha,
            strict_counts=False,
        )
        assert (size1, sha1, nt1, nkv1) == (size2, sha2, nt2, nkv2), "non-deterministic output"

        # 2. Metadata, dropped keys, voices, raw tensor bytes preserved.
        out_info = _assert_output_clean(
            out1,
            expected_bb_sha=bb_sha,
            expected_mm_sha=mm_sha,
            expected_tensor_count=len(bb_tensors) + len(mm_non_voice) + len(ENGLISH_VOICES),
        )
        assert "voice.ef_dora" not in out_info.tensors
        for name, _, _, expected_bytes in bb_tensors + mm_non_voice:
            assert _read_tensor_bytes(out1, out_info, name) == expected_bytes, (
                f"tensor bytes altered for {name}"
            )

        # 3. Wrong source SHA-256 refused (both backbone and mmproj).
        _expect_convert_error(
            "wrong backbone sha256",
            lambda: convert_files(
                syn_bb,
                syn_mm,
                td / "bad_bb.gguf",
                expected_backbone_sha256="0" * 64,
                expected_mmproj_sha256=mm_sha,
                strict_counts=False,
            ),
        )
        _expect_convert_error(
            "wrong mmproj sha256",
            lambda: convert_files(
                syn_bb,
                syn_mm,
                td / "bad_mm.gguf",
                expected_backbone_sha256=bb_sha,
                expected_mmproj_sha256="f" * 64,
                strict_counts=False,
            ),
        )

        # 4. Missing English voice refused.
        syn_mm_missing = td / "mm_missing.gguf"
        mm_missing_sha = _write_synthetic_gguf(
            syn_mm_missing, _build_synthetic_mmproj_kv(), mm_non_voice + mm_voices[:-1]
        )
        _expect_convert_error(
            "missing voice tensor",
            lambda: convert_files(
                syn_bb,
                syn_mm_missing,
                td / "bad_missing.gguf",
                expected_backbone_sha256=bb_sha,
                expected_mmproj_sha256=mm_missing_sha,
                strict_counts=False,
            ),
        )

        # 5. Wrong voice shape refused.
        bad_shape_voices = list(mm_voices)
        bad_shape_voices[0] = (
            bad_shape_voices[0][0],
            (128, 510),
            EXPECTED_VOICE_DTYPE,
            struct.pack("<f", 0.25) * (128 * 510),
        )
        syn_mm_shape = td / "mm_shape.gguf"
        mm_shape_sha = _write_synthetic_gguf(
            syn_mm_shape, _build_synthetic_mmproj_kv(), mm_non_voice + bad_shape_voices
        )
        _expect_convert_error(
            "wrong voice shape",
            lambda: convert_files(
                syn_bb,
                syn_mm_shape,
                td / "bad_shape.gguf",
                expected_backbone_sha256=bb_sha,
                expected_mmproj_sha256=mm_shape_sha,
                strict_counts=False,
            ),
        )

        # 6. Wrong voice dtype (F16 instead of F32) refused.
        bad_dtype_voices = list(mm_voices)
        bad_dtype_voices[0] = (
            bad_dtype_voices[0][0],
            EXPECTED_VOICE_DIMS,
            1,  # F16
            struct.pack("<e", 0.25) * (256 * 510),
        )
        syn_mm_dtype = td / "mm_dtype.gguf"
        mm_dtype_sha = _write_synthetic_gguf(
            syn_mm_dtype, _build_synthetic_mmproj_kv(), mm_non_voice + bad_dtype_voices
        )
        _expect_convert_error(
            "wrong voice dtype",
            lambda: convert_files(
                syn_bb,
                syn_mm_dtype,
                td / "bad_dtype.gguf",
                expected_backbone_sha256=bb_sha,
                expected_mmproj_sha256=mm_dtype_sha,
                strict_counts=False,
            ),
        )

        # 7. Wrong vocab size refused.
        syn_bb_vocab = td / "bb_vocab.gguf"
        bb_vocab_sha = _write_synthetic_gguf(
            syn_bb_vocab, _build_synthetic_backbone_kv(vocab_size=177), bb_tensors
        )
        _expect_convert_error(
            "wrong vocab size",
            lambda: convert_files(
                syn_bb_vocab,
                syn_mm,
                td / "bad_vocab.gguf",
                expected_backbone_sha256=bb_vocab_sha,
                expected_mmproj_sha256=mm_sha,
                strict_counts=False,
            ),
        )

        # 8. CLI refuses mismatched source hash with non-zero exit code.
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--backbone",
                str(syn_bb),
                "--mmproj",
                str(syn_mm),
                "--out",
                str(td / "cli_reject.gguf"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, "CLI accepted mismatched hash"
        assert "SHA-256 mismatch" in proc.stderr, f"unexpected stderr: {proc.stderr!r}"

        print("OK: synthetic self-checks passed (8/8)")

        # Optionally verify real source files if present.
        if check_real or (backbone_path.is_file() and mmproj_path.is_file()):
            if not (backbone_path.is_file() and mmproj_path.is_file()):
                print(
                    f"ERROR: real source files not found ({backbone_path}, {mmproj_path})",
                    file=sys.stderr,
                )
                return 1
            real_out1 = td / "real1.gguf"
            real_out2 = td / "real2.gguf"
            rsize1, rsha1, rnt1, rnkv1 = convert_files(
                backbone_path, mmproj_path, real_out1, strict_counts=True
            )
            rsize2, rsha2, rnt2, rnkv2 = convert_files(
                backbone_path, mmproj_path, real_out2, strict_counts=True
            )
            assert (rsize1, rsha1, rnt1, rnkv1) == (rsize2, rsha2, rnt2, rnkv2), (
                "real conversion is not deterministic"
            )
            _assert_output_clean(
                real_out1,
                expected_bb_sha=EXPECTED_BACKBONE_SHA256,
                expected_mm_sha=EXPECTED_MMPROJ_SHA256,
                expected_tensor_count=EXPECTED_BACKBONE_TENSORS
                + EXPECTED_MMPROJ_NON_VOICE_TENSORS
                + len(ENGLISH_VOICES),
            )
            print(
                f"OK: real conversion check passed "
                f"(size={rsize1} bytes, sha256={rsha1}, tensors={rnt1}, kv={rnkv1})"
            )
        else:
            print("NOTE: real source files not present locally; synthetic checks only")

    return 0


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Convert pinned Kokoro-82M GGUF files into a clean siren GGUF."
    )
    parser.add_argument(
        "--backbone",
        type=Path,
        default=repo_root / DEFAULT_BACKBONE_REL,
        help="Path to Kokoro-82M-F32.gguf",
    )
    parser.add_argument(
        "--mmproj",
        type=Path,
        default=repo_root / DEFAULT_MMPROJ_REL,
        help="Path to mmproj-Kokoro-82M-F16.gguf",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root / DEFAULT_OUT_REL,
        help="Output path for siren-kokoro-82m-f16.gguf",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run self-checks (synthetic tests, plus real files if available).",
    )
    parser.add_argument(
        "--check-real",
        action="store_true",
        help="Require and verify real source files during --check.",
    )
    args = parser.parse_args(argv)

    try:
        if args.check or args.check_real:
            return _run_self_checks(args.backbone, args.mmproj, check_real=args.check_real)

        out_size, out_sha, n_tensors, n_kv = convert_files(
            args.backbone, args.mmproj, args.out, strict_counts=True
        )
        print(
            f"OK: wrote {args.out} "
            f"(size={out_size} bytes, sha256={out_sha}, tensors={n_tensors}, kv={n_kv})"
        )
        return 0
    except ConvertError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
