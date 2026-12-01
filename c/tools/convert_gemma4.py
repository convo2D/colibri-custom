#!/usr/bin/env python3
"""Offline converter for Gemma 4 (Dense & MoE) checkpoints -> Colibri safetensors.

Supports:
  - Native BF16 / FP16 / F32 safetensors passthrough or dtype conversion
  - int4-gs64 group-scaled quantization matching c/quant.h (matmul_i4_grouped):
      * packed uint8 nibbles + 8: low nibble = even col (2k), high nibble = odd col (2k+1)
      * F32 scales with shape [O, ceil(I/64)] stored under `<tensor_name>.scales`
  - Both Gemma 4 Dense and Gemma 4 MoE (split or fused expert tensors)
  - Optional stripping of multimodal `model.language_model.` prefix and `text_config` flattening
  - Strictly offline (no Hugging Face network downloads), streaming shard-by-shard for low RSS.

Usage:
  python3 c/tools/convert_gemma4.py --model ./gemma4_bf16 --out ./gemma4_i4 --quant int4-gs64
  python3 c/tools/convert_gemma4.py --model ./gemma4_bf16 --out ./gemma4_fp16 --quant fp16
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


GROUP_SIZE = 64
META_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)

DENSE_PROJ_RE = re.compile(
    r"^model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.weight$"
)
EXPERT_PROJ_RE = re.compile(
    r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$"
)
FUSED_GATE_UP_RE = re.compile(r"^model\.layers\.(\d+)\.(?:mlp\.)?experts\.gate_up_proj$")
FUSED_DOWN_RE = re.compile(r"^model\.layers\.(\d+)\.(?:mlp\.)?experts\.down_proj$")

NON_TEXT_PREFIXES = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.multi_modal_projector.",
    "model.visual.",
    "model.audio.",
    "vision_tower.",
    "audio_tower.",
    "multi_modal_projector.",
)

DTYPE_ITEMSIZE = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U8": 1,
    "I8": 1,
    "I32": 4,
    "I64": 8,
}

STREAM_CHUNK_BYTES = 16 * 1024 * 1024

DTYPE_NUMPY = {
    "F32": np.float32,
    "F16": np.float16,
    "U8": np.uint8,
    "I8": np.int8,
    "I32": np.int32,
    "I64": np.int64,
}


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
    return u16.tobytes()


def f32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float16).tobytes()


def f32_to_f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


class SafetensorsReader:
    """Minimal streaming safetensors reader backed by read-only mmap."""

    def __init__(self, path: Path):
        self.path = path
        self._fp = open(path, "rb")
        self._mm: Optional[mmap.mmap] = None
        self._mv: Optional[memoryview] = None
        hdr_len_bytes = self._fp.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (hlen,) = struct.unpack("<Q", hdr_len_bytes)
        if hlen > 512 * 1024 * 1024:
            raise ValueError(f"Implausible safetensors header length {hlen} in {path}")
        hdr_raw = self._fp.read(hlen)
        if len(hdr_raw) != hlen:
            raise ValueError(f"Truncated safetensors header in {path}")
        self.header: dict = json.loads(hdr_raw.decode("utf-8"))
        self.data_base = 8 + hlen
        self.tensors: Dict[str, dict] = {
            k: v for k, v in self.header.items() if k != "__metadata__"
        }
        self._file_size = os.fstat(self._fp.fileno()).st_size
        if self._file_size > 0:
            self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
            if hasattr(self._mm, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
                try:
                    self._mm.madvise(mmap.MADV_SEQUENTIAL)
                except OSError:
                    pass
            self._mv = memoryview(self._mm)

    def close(self) -> None:
        if self._mv is not None:
            self._mv.release()
            self._mv = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "SafetensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def keys(self) -> List[str]:
        return list(self.tensors.keys())

    def meta(self, name: str) -> Tuple[str, Tuple[int, ...], Tuple[int, int]]:
        info = self.tensors[name]
        return info["dtype"], tuple(info["shape"]), tuple(info["data_offsets"])

    def read_view(self, name: str) -> Tuple[str, Tuple[int, ...], memoryview]:
        dtype, shape, (start, end) = self.meta(name)
        abs_start = self.data_base + start
        abs_end = self.data_base + end
        if abs_end > self._file_size or abs_start > abs_end:
            raise ValueError(f"Truncated tensor {name} in {self.path}")
        if self._mv is None:
            return dtype, shape, memoryview(b"")
        return dtype, shape, self._mv[abs_start:abs_end]

    def release_tensor(self, name: str) -> None:
        """Advise kernel to drop resident pages for a processed tensor."""
        if self._mm is None or not hasattr(self._mm, "madvise") or not hasattr(mmap, "MADV_DONTNEED"):
            return
        _, _, (start, end) = self.meta(name)
        ps = mmap.PAGESIZE
        p_start = ((self.data_base + start + ps - 1) // ps) * ps
        p_end = ((self.data_base + end) // ps) * ps
        if p_end > p_start:
            try:
                self._mm.madvise(mmap.MADV_DONTNEED, p_start, p_end - p_start)
            except OSError:
                pass

    def read_raw(self, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        dtype, shape, mv = self.read_view(name)
        try:
            return dtype, shape, bytes(mv)
        finally:
            mv.release()

    def read_f32(self, name: str) -> np.ndarray:
        dtype, shape, mv = self.read_view(name)
        try:
            return buffer_to_f32(mv, dtype, shape, name)
        finally:
            mv.release()


def buffer_to_f32(
    raw: Union[bytes, memoryview], dtype: str, shape: Tuple[int, ...], name: str = ""
) -> np.ndarray:
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Cannot convert dtype {dtype} of {name} to float32")


def f32_to_dtype_bytes(arr: np.ndarray, target_fp: str) -> bytes:
    if target_fp == "BF16":
        return f32_to_bf16_bytes(arr)
    if target_fp == "F16":
        return f32_to_f16_bytes(arr)
    if target_fp == "F32":
        return f32_to_f32_bytes(arr)
    raise ValueError(f"Unsupported target_fp: {target_fp}")


def write_safetensors(
    path: Path,
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Atomically write a safetensors file from {name: (dtype_str, shape, raw_bytes)}."""
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    ordered_names = sorted(tensors.keys())
    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        nbytes = len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with spaces per safetensors spec
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = path.with_suffix(".safetensors.tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for name in ordered_names:
            fp.write(tensors[name][2])
    os.replace(tmp_path, path)


def quant_int4_grouped(
    w: np.ndarray, gs: int = GROUP_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    """Group-wise symmetric int4 quantization matching c/quant.h matmul_i4_grouped.

    Args:
        w: float32 array of shape [O, I]
        gs: group size along input axis I (default 64)

    Returns:
        q4: uint8 array of shape [O, (I + 1) // 2], nibbles + 8
            (low nibble = even column 2k, high nibble = odd column 2k+1)
        scales: float32 array of shape [O, ceil(I / gs)]
    """
    if w.ndim != 2:
        raise ValueError(f"quant_int4_grouped expects 2D tensor, got shape {w.shape}")
    w_f32 = np.asarray(w, dtype=np.float32)
    O, I = w_f32.shape
    ng = (I + gs - 1) // gs
    ipad = ng * gs
    if ipad != I:
        wpad = np.zeros((O, ipad), dtype=np.float32)
        wpad[:, :I] = w_f32
    else:
        wpad = w_f32

    wr = wpad.reshape(O, ng, gs)
    amax = np.abs(wr).max(axis=2, keepdims=True)
    scales = np.maximum(amax / 7.0, 1e-12).astype(np.float32)
    q = np.clip(np.rint(wr / scales), -8, 7).astype(np.int32)
    q = q.reshape(O, ipad)[:, :I]

    rb = (I + 1) // 2
    q4 = np.zeros((O, rb), dtype=np.uint8)
    v0 = (q[:, 0::2] + 8).astype(np.uint8)
    q4[:, : v0.shape[1]] = v0
    if I > 1:
        v1 = (q[:, 1::2] + 8).astype(np.uint8)
        q4[:, : v1.shape[1]] |= v1 << 4

    return q4, scales[:, :, 0].astype(np.float32)


def normalize_tensor_name(name: str) -> Optional[str]:
    """Normalize HF Gemma 4 tensor names to text-only `model.*` layout."""
    if name.startswith(NON_TEXT_PREFIXES):
        return None
    if name.startswith("model.language_model."):
        name = "model." + name[len("model.language_model.") :]
    elif name.startswith("language_model."):
        name = name[len("language_model.") :]
    if name.startswith(NON_TEXT_PREFIXES):
        return None
    return name


def iter_input_shards(src_dir: Path) -> List[Path]:
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        files = sorted(set(idx.get("weight_map", {}).values()))
        if files:
            return [src_dir / f for f in files]
    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")
    return shards


def convert_tensor_entry(
    name: str,
    dtype: str,
    shape: Tuple[int, ...],
    raw: bytes,
    quant: str,
    target_fp: str,
    quant_dense: bool,
    group_size: int,
) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    """Convert one normalized tensor into 1 (fp) or 2 (int4 + .scales) output tensors."""
    is_expert = bool(EXPERT_PROJ_RE.match(name))
    is_dense_proj = bool(DENSE_PROJ_RE.match(name))
    should_quant = (
        quant == "int4-gs64"
        and len(shape) == 2
        and (is_expert or (quant_dense and is_dense_proj))
    )

    if should_quant:
        if dtype == "BF16":
            arr = bf16_bytes_to_f32(raw, shape)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        else:
            raise ValueError(f"Cannot quantize tensor {name} with dtype {dtype}")
        q4, scales = quant_int4_grouped(arr, gs=group_size)
        return {
            name: ("U8", tuple(q4.shape), q4.tobytes()),
            f"{name}.scales": ("F32", tuple(scales.shape), scales.tobytes()),
        }

    # Non-quantized tensor: keep or convert floating dtype
    if target_fp == "keep" or dtype not in ("BF16", "F16", "F32"):
        return {name: (dtype, shape, raw)}

    # Keep 1D norms/biases in F32 if already F32, or convert if target_fp explicitly requested
    if dtype == target_fp:
        return {name: (dtype, shape, raw)}

    if dtype == "BF16":
        arr = bf16_bytes_to_f32(raw, shape)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    else:
        arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)

    if target_fp == "BF16":
        out_raw = f32_to_bf16_bytes(arr)
    elif target_fp == "F16":
        out_raw = f32_to_f16_bytes(arr)
    elif target_fp == "F32":
        out_raw = f32_to_f32_bytes(arr)
    else:
        raise ValueError(f"Unsupported target_fp: {target_fp}")
    return {name: (target_fp, shape, out_raw)}


class _ShardWriter:
    """Stream converted tensors to disk so peak RAM stays independent of shard size."""

    def __init__(self, out_dir: Path, max_shard_bytes: int, metadata: Dict[str, str]):
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self.metadata = {str(k): str(v) for k, v in metadata.items()}
        self.written_shards: List[Path] = []
        self.weight_map: Dict[str, str] = {}
        self._data_tmp = out_dir / ".shard_data.tmp"
        self._data_fp = open(self._data_tmp, "wb")
        self._pending_meta: Dict[str, Tuple[str, Tuple[int, ...], int, int]] = {}
        self._pending_bytes = 0

    def _write_chunked(self, buf: Union[bytes, bytearray, memoryview]) -> None:
        mv = memoryview(buf)
        try:
            n = len(mv)
            for off in range(0, n, STREAM_CHUNK_BYTES):
                self._data_fp.write(mv[off : off + STREAM_CHUNK_BYTES])
        finally:
            mv.release()

    def add_bytes(
        self,
        name: str,
        dtype: str,
        shape: Tuple[int, ...],
        data: Union[bytes, bytearray, memoryview],
    ) -> None:
        nbytes = len(data)
        start = self._pending_bytes
        self._write_chunked(data)
        self._pending_bytes += nbytes
        self._pending_meta[name] = (dtype, shape, start, self._pending_bytes)

    def add_converted_view(
        self,
        name: str,
        dtype: str,
        shape: Tuple[int, ...],
        mv: memoryview,
        target_fp: str,
    ) -> None:
        """Stream a non-quantized tensor view to the shard data file in bounded chunks."""
        if target_fp == "keep" or dtype == target_fp or dtype not in ("BF16", "F16", "F32"):
            self.add_bytes(name, dtype, shape, mv)
            return

        elem_bytes = DTYPE_ITEMSIZE[dtype]
        chunk_elems = max(1, STREAM_CHUNK_BYTES // 4)
        chunk_bytes = chunk_elems * elem_bytes
        total_bytes = len(mv)
        start = self._pending_bytes
        for off in range(0, total_bytes, chunk_bytes):
            sub_mv = mv[off : off + chunk_bytes]
            try:
                n_elems = len(sub_mv) // elem_bytes
                arr = buffer_to_f32(sub_mv, dtype, (n_elems,), name)
                out_chunk = f32_to_dtype_bytes(arr, target_fp)
                self._data_fp.write(out_chunk)
                self._pending_bytes += len(out_chunk)
            finally:
                sub_mv.release()
        self._pending_meta[name] = (target_fp, shape, start, self._pending_bytes)

    def maybe_flush(self) -> None:
        if self._pending_bytes >= self.max_shard_bytes:
            self.flush()

    def flush(self) -> None:
        if not self._pending_meta:
            return
        self._data_fp.close()
        idx = len(self.written_shards) + 1
        shard_path = self.out_dir / f"shard-{idx:05d}.safetensors"
        tmp_shard = shard_path.with_suffix(".safetensors.tmp")

        header: dict = {"__metadata__": dict(self.metadata)}
        for name in sorted(self._pending_meta.keys()):
            dtype, shape, start, end = self._pending_meta[name]
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [start, end],
            }
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad

        with open(tmp_shard, "wb") as out_fp:
            out_fp.write(struct.pack("<Q", len(hdr_bytes)))
            out_fp.write(hdr_bytes)
            with open(self._data_tmp, "rb") as in_fp:
                while True:
                    chunk = in_fp.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    out_fp.write(chunk)
        os.replace(tmp_shard, shard_path)
        self.written_shards.append(shard_path)
        for name in self._pending_meta:
            self.weight_map[name] = shard_path.name

        self._pending_meta = {}
        self._pending_bytes = 0
        self._data_fp = open(self._data_tmp, "wb")

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if not self._data_fp.closed:
                self._data_fp.close()
            if self._data_tmp.exists():
                self._data_tmp.unlink()


def _slice_3d_view(
    mv: memoryview,
    dtype: str,
    shape: Tuple[int, int, int],
    expert_idx: int,
    row_start: int,
    row_end: int,
) -> memoryview:
    _, rows, cols = shape
    elem_bytes = DTYPE_ITEMSIZE[dtype]
    expert_stride = rows * cols * elem_bytes
    base = expert_idx * expert_stride
    return mv[base + row_start * cols * elem_bytes : base + row_end * cols * elem_bytes]


def convert_checkpoint(
    src_dir: Path,
    out_dir: Path,
    quant: str = "int4-gs64",
    fp_dtype: str = "keep",
    quant_dense: bool = False,
    group_size: int = GROUP_SIZE,
    max_shard_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source model directory not found: {src_dir}")
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json missing in {src_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load and normalize config.json
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(cfg.get("text_config"), dict):
        tc = cfg["text_config"]
        merged = dict(cfg)
        for k, v in tc.items():
            merged.setdefault(k, v)
        cfg = merged
    cfg.setdefault("model_type", "gemma4")
    if quant == "int4-gs64":
        cfg["quantization_config"] = {
            "quant_method": "colibri_int4_gs64",
            "group_size": group_size,
            "quant_dense": bool(quant_dense),
        }
    else:
        cfg.pop("quantization_config", None)

    target_fp_map = {"keep": "keep", "bf16": "BF16", "fp16": "F16", "f32": "F32"}
    if fp_dtype not in target_fp_map:
        raise ValueError(f"Unsupported fp_dtype: {fp_dtype}")
    target_fp = target_fp_map[fp_dtype]

    in_shards = iter_input_shards(src_dir)
    writer = _ShardWriter(
        out_dir,
        max_shard_bytes=max_shard_bytes,
        metadata={"format": "pt", "colibri.arch": "gemma4", "colibri.quant": quant},
    )
    total_tensors = 0
    quantized_tensors = 0

    def emit_expert_slice(
        t_name: str,
        t_dtype: str,
        t_shape: Tuple[int, int],
        sub_mv: memoryview,
    ) -> None:
        nonlocal total_tensors, quantized_tensors
        total_tensors += 1
        if quant == "int4-gs64":
            arr = buffer_to_f32(sub_mv, t_dtype, t_shape, t_name)
            q4, scales = quant_int4_grouped(arr, gs=group_size)
            writer.add_bytes(t_name, "U8", tuple(q4.shape), q4.tobytes())
            writer.add_bytes(f"{t_name}.scales", "F32", tuple(scales.shape), scales.tobytes())
            quantized_tensors += 1
        else:
            writer.add_converted_view(t_name, t_dtype, t_shape, sub_mv, target_fp)
        writer.maybe_flush()

    try:
        for shard_path in in_shards:
            with SafetensorsReader(shard_path) as reader:
                for raw_name in reader.keys():
                    norm_name = normalize_tensor_name(raw_name)
                    if norm_name is None:
                        continue
                    dtype, shape, mv = reader.read_view(raw_name)

                    # Split fused MoE expert tensors one expert at a time for < 2 GB RSS
                    m_gu = FUSED_GATE_UP_RE.match(norm_name)
                    m_dn = FUSED_DOWN_RE.match(norm_name)
                    if m_gu and len(shape) == 3:
                        layer_idx = m_gu.group(1)
                        num_e, two_inter, hidden = shape
                        inter = two_inter // 2
                        for e in range(num_e):
                            g_mv = _slice_3d_view(mv, dtype, (num_e, two_inter, hidden), e, 0, inter)
                            emit_expert_slice(
                                f"model.layers.{layer_idx}.mlp.experts.{e}.gate_proj.weight",
                                dtype,
                                (inter, hidden),
                                g_mv,
                            )
                            g_mv.release()
                            u_mv = _slice_3d_view(
                                mv, dtype, (num_e, two_inter, hidden), e, inter, two_inter
                            )
                            emit_expert_slice(
                                f"model.layers.{layer_idx}.mlp.experts.{e}.up_proj.weight",
                                dtype,
                                (inter, hidden),
                                u_mv,
                            )
                            u_mv.release()
                    elif m_dn and len(shape) == 3:
                        layer_idx = m_dn.group(1)
                        num_e, hidden, inter = shape
                        for e in range(num_e):
                            d_mv = _slice_3d_view(mv, dtype, (num_e, hidden, inter), e, 0, hidden)
                            emit_expert_slice(
                                f"model.layers.{layer_idx}.mlp.experts.{e}.down_proj.weight",
                                dtype,
                                (hidden, inter),
                                d_mv,
                            )
                            d_mv.release()
                    else:
                        is_expert = bool(EXPERT_PROJ_RE.match(norm_name))
                        is_dense_proj = bool(DENSE_PROJ_RE.match(norm_name))
                        should_quant = (
                            quant == "int4-gs64"
                            and len(shape) == 2
                            and (is_expert or (quant_dense and is_dense_proj))
                        )
                        total_tensors += 1
                        if should_quant:
                            arr = buffer_to_f32(mv, dtype, shape, norm_name)
                            q4, scales = quant_int4_grouped(arr, gs=group_size)
                            writer.add_bytes(norm_name, "U8", tuple(q4.shape), q4.tobytes())
                            writer.add_bytes(
                                f"{norm_name}.scales", "F32", tuple(scales.shape), scales.tobytes()
                            )
                            quantized_tensors += 1
                        else:
                            writer.add_converted_view(norm_name, dtype, shape, mv, target_fp)
                        writer.maybe_flush()

                    mv.release()
                    reader.release_tensor(raw_name)
    finally:
        writer.close()

    written_shards = writer.written_shards
    weight_map = writer.weight_map

    # Rename single shard to model.safetensors for simplicity
    if len(written_shards) == 1:
        single_path = out_dir / "model.safetensors"
        os.replace(written_shards[0], single_path)
        for k in weight_map:
            weight_map[k] = "model.safetensors"
    elif len(written_shards) > 1:
        total_shards = len(written_shards)
        new_names: Dict[str, str] = {}
        for i, p in enumerate(written_shards, start=1):
            final_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
            os.replace(p, out_dir / final_name)
            new_names[p.name] = final_name
        weight_map = {k: new_names[v] for k, v in weight_map.items()}
        index_obj = {"metadata": {"format": "colibri-gemma4"}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2), encoding="utf-8"
        )

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for mf in META_FILES:
        src_mf = src_dir / mf
        if src_mf.is_file():
            shutil.copy2(src_mf, out_dir / mf)

    return {
        "total_tensors": total_tensors,
        "quantized_tensors": quantized_tensors,
        "shards": len(written_shards),
        "quant": quant,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Offline Gemma 4 (Dense/MoE) safetensors converter (bf16/fp16/int4-gs64)"
    )
    ap.add_argument("--model", required=True, help="Local input Gemma 4 checkpoint directory")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument(
        "--quant",
        choices=["int4-gs64", "bf16", "fp16", "none"],
        default="int4-gs64",
        help="Quantization mode (default: int4-gs64 for experts)",
    )
    ap.add_argument(
        "--fp-dtype",
        choices=["keep", "bf16", "fp16", "f32"],
        default="keep",
        help="Target dtype for non-quantized floating tensors (default: keep)",
    )
    ap.add_argument(
        "--quant-dense",
        action="store_true",
        help="Also quantize dense 2D attention/MLP projections to int4-gs64",
    )
    ap.add_argument(
        "--shard-mb",
        type=int,
        default=2048,
        help="Max output shard size in MB (default: 2048)",
    )
    args = ap.parse_args(argv)

    fp_dtype = args.fp_dtype
    quant = args.quant
    if quant in ("bf16", "fp16") and fp_dtype == "keep":
        fp_dtype = quant

    stats = convert_checkpoint(
        Path(args.model),
        Path(args.out),
        quant=quant,
        fp_dtype=fp_dtype,
        quant_dense=args.quant_dense,
        max_shard_bytes=args.shard_mb * 1024 * 1024,
    )
    print(
        f"Converted {args.model} -> {args.out}: "
        f"{stats['total_tensors']} tensors ({stats['quantized_tensors']} int4-gs64), "
        f"{stats['shards']} shard(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
