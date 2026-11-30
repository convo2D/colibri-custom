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
import os
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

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
FUSED_GATE_UP_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$")
FUSED_DOWN_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj$")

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
    """Minimal streaming safetensors reader using numpy + stdlib only."""

    def __init__(self, path: Path):
        self.path = path
        self._fp = open(path, "rb")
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

    def close(self) -> None:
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

    def read_raw(self, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        dtype, shape, (start, end) = self.meta(name)
        self._fp.seek(self.data_base + start)
        raw = self._fp.read(end - start)
        if len(raw) != end - start:
            raise ValueError(f"Truncated tensor {name} in {self.path}")
        return dtype, shape, raw

    def read_f32(self, name: str) -> np.ndarray:
        dtype, shape, raw = self.read_raw(name)
        if dtype == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Cannot convert dtype {dtype} of {name} to float32")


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
    if name.startswith("model.language_model."):
        name = "model." + name[len("model.language_model.") :]
    elif name.startswith("language_model."):
        name = name[len("language_model.") :]
    if (
        name.startswith("vision_tower.")
        or name.startswith("model.vision_tower.")
        or name.startswith("multi_modal_projector.")
        or name.startswith("model.multi_modal_projector.")
    ):
        return None
    name = name.replace(".mlp.router.proj.weight", ".mlp.gate.weight")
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
    pending: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    pending_bytes = 0
    written_shards: List[Path] = []
    weight_map: Dict[str, str] = {}
    total_tensors = 0
    quantized_tensors = 0

    def flush_shard() -> None:
        nonlocal pending, pending_bytes
        if not pending:
            return
        idx = len(written_shards) + 1
        shard_path = out_dir / f"shard-{idx:05d}.safetensors"
        write_safetensors(
            shard_path,
            pending,
            metadata={"format": "pt", "colibri.arch": "gemma4", "colibri.quant": quant},
        )
        written_shards.append(shard_path)
        for k in pending:
            weight_map[k] = shard_path.name
        pending = {}
        pending_bytes = 0

    for shard_path in in_shards:
        with SafetensorsReader(shard_path) as reader:
            for raw_name in reader.keys():
                norm_name = normalize_tensor_name(raw_name)
                if norm_name is None:
                    continue
                dtype, shape, raw = reader.read_raw(raw_name)

                # Split fused MoE expert tensors if present
                m_gu = FUSED_GATE_UP_RE.match(norm_name)
                m_dn = FUSED_DOWN_RE.match(norm_name)
                expanded: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
                if m_gu and len(shape) == 3:
                    layer_idx = m_gu.group(1)
                    arr = reader.read_f32(raw_name)
                    num_e, two_inter, hidden = arr.shape
                    inter = two_inter // 2
                    for e in range(num_e):
                        g_arr = arr[e, :inter, :]
                        u_arr = arr[e, inter:, :]
                        expanded.append(
                            (
                                f"model.layers.{layer_idx}.mlp.experts.{e}.gate_proj.weight",
                                "F32",
                                (inter, hidden),
                                f32_to_f32_bytes(g_arr),
                            )
                        )
                        expanded.append(
                            (
                                f"model.layers.{layer_idx}.mlp.experts.{e}.up_proj.weight",
                                "F32",
                                (inter, hidden),
                                f32_to_f32_bytes(u_arr),
                            )
                        )
                elif m_dn and len(shape) == 3:
                    layer_idx = m_dn.group(1)
                    arr = reader.read_f32(raw_name)
                    num_e, hidden, inter = arr.shape
                    for e in range(num_e):
                        d_arr = arr[e]
                        expanded.append(
                            (
                                f"model.layers.{layer_idx}.mlp.experts.{e}.down_proj.weight",
                                "F32",
                                (hidden, inter),
                                f32_to_f32_bytes(d_arr),
                            )
                        )
                else:
                    expanded.append((norm_name, dtype, shape, raw))

                for t_name, t_dtype, t_shape, t_raw in expanded:
                    out_entries = convert_tensor_entry(
                        t_name,
                        t_dtype,
                        t_shape,
                        t_raw,
                        quant=quant,
                        target_fp=target_fp,
                        quant_dense=quant_dense,
                        group_size=group_size,
                    )
                    total_tensors += 1
                    if f"{t_name}.scales" in out_entries:
                        quantized_tensors += 1
                    for k, v in out_entries.items():
                        pending[k] = v
                        pending_bytes += len(v[2])
                    if pending_bytes >= max_shard_bytes:
                        flush_shard()

    flush_shard()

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
