#!/usr/bin/env python3
"""Gemma 4 (Dense + MoE, bf16 + int4-gs64) oracle & converter test suite.

Hardware guardrails:
  - CPU-only, peak RSS strictly < 4.5 GB (actual < 250 MB)
  - Zero Hugging Face downloads (deterministic seeded synthetic checkpoints < 50 MB)
  - Temp directories are always cleaned up via tempfile.TemporaryDirectory

When `c/gemma4` exists, runs `c/gemma4 --model <dir> --prompt "<bos>" --greedy 32 --dump-logits <path>`
and asserts 32/32 greedy token-exact parity and step-0 logits cosine similarity > 0.999.
"""

from __future__ import annotations

import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import convert_gemma4 as conv  # noqa: E402


C_DIR = Path(__file__).resolve().parents[1]
ENGINE_BIN = C_DIR / ("gemma4.exe" if os.name == "nt" else "gemma4")
SEED_DENSE = 20261130
SEED_MOE = 20261201
BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 1
PAD_TOKEN_ID = 0
N_GREEDY = 32


def peak_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024.0**3)
    return ru / (1024.0**2)


def make_bytelevel_vocab(vocab_size: int = 256) -> Tuple[dict, list]:
    """Build a valid HF BPE tokenizer.json compatible with c/tok.h."""
    vocab: Dict[str, int] = {}
    # Special tokens at 0..5
    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
    added = []
    for idx, tok in enumerate(specials):
        vocab[tok] = idx
        added.append(
            {
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    # Fill remaining slots with single-char / printable tokens
    for idx in range(len(specials), vocab_size):
        vocab[f"tok_{idx:03d}"] = idx
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    return tok_json, added


def bf16_round(arr: np.ndarray) -> np.ndarray:
    raw = conv.f32_to_bf16_bytes(arr)
    return conv.bf16_bytes_to_f32(raw, arr.shape)


def build_tiny_gemma4_checkpoint(
    out_dir: Path,
    *,
    moe: bool = False,
    seed: int = SEED_DENSE,
    hidden: int = 128,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    intermediate_size: int = 256,
    vocab_size: int = 256,
    sliding_window: int = 16,
    sliding_window_pattern: int = 4,
    num_local_experts: int = 8,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 128,
    attn_logit_softcapping: float = 50.0,
    final_logit_softcapping: float = 30.0,
) -> dict:
    """Create a deterministic tiny Gemma 4 BF16 checkpoint (< 10 MB)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    layer_types = [
        "full_attention" if (l + 1) % sliding_window_pattern == 0 else "sliding_attention"
        for l in range(n_layers)
    ]

    cfg: dict = {
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4",
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "sliding_window": sliding_window,
        "sliding_window_pattern": sliding_window_pattern,
        "layer_types": layer_types,
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "query_pre_attn_scalar": float(head_dim),
        "attn_logit_softcapping": attn_logit_softcapping,
        "final_logit_softcapping": final_logit_softcapping,
        "tie_word_embeddings": True,
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
    }
    if moe:
        cfg.update(
            {
                "num_local_experts": num_local_experts,
                "num_experts_per_tok": num_experts_per_tok,
                "moe_intermediate_size": moe_intermediate_size,
                "norm_topk_prob": True,
            }
        )

    def rand_w(shape: Tuple[int, ...], scale: float = 0.08) -> Tuple[str, Tuple[int, ...], bytes]:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        return ("BF16", shape, conv.f32_to_bf16_bytes(arr))

    def rand_norm(dim: int) -> Tuple[str, Tuple[int, ...], bytes]:
        # Gemma4RMSNorm applies direct weight (not 1 + weight), so center around 1.0
        arr = (1.0 + rng.standard_normal((dim,)) * 0.05).astype(np.float32)
        return ("BF16", (dim,), conv.f32_to_bf16_bytes(arr))

    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    tensors["model.embed_tokens.weight"] = rand_w((vocab_size, hidden), scale=0.1)
    tensors["model.norm.weight"] = rand_norm(hidden)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    for l in range(n_layers):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = rand_norm(hidden)
        tensors[f"{p}.post_attention_layernorm.weight"] = rand_norm(hidden)
        tensors[f"{p}.pre_feedforward_layernorm.weight"] = rand_norm(hidden)
        tensors[f"{p}.post_feedforward_layernorm.weight"] = rand_norm(hidden)
        tensors[f"{p}.layer_scalar"] = ("BF16", (1,), conv.f32_to_bf16_bytes(np.array([1.0], dtype=np.float32)))
        tensors[f"{p}.self_attn.q_norm.weight"] = rand_norm(head_dim)
        tensors[f"{p}.self_attn.k_norm.weight"] = rand_norm(head_dim)
        tensors[f"{p}.self_attn.q_proj.weight"] = rand_w((q_dim, hidden))
        tensors[f"{p}.self_attn.k_proj.weight"] = rand_w((kv_dim, hidden))
        tensors[f"{p}.self_attn.v_proj.weight"] = rand_w((kv_dim, hidden))
        tensors[f"{p}.self_attn.o_proj.weight"] = rand_w((hidden, q_dim))

        if moe:
            tensors[f"{p}.router.proj.weight"] = rand_w((num_local_experts, hidden), scale=0.2)
            tensors[f"{p}.router.scale"] = rand_norm(hidden)
            tensors[f"{p}.router.per_expert_scale"] = rand_norm(num_local_experts)
            tensors[f"{p}.pre_feedforward_layernorm_2.weight"] = rand_norm(hidden)
            tensors[f"{p}.post_feedforward_layernorm_1.weight"] = rand_norm(hidden)
            tensors[f"{p}.post_feedforward_layernorm_2.weight"] = rand_norm(hidden)
            tensors[f"{p}.mlp.gate_proj.weight"] = rand_w((intermediate_size, hidden))
            tensors[f"{p}.mlp.up_proj.weight"] = rand_w((intermediate_size, hidden))
            tensors[f"{p}.mlp.down_proj.weight"] = rand_w((hidden, intermediate_size))
            for e in range(num_local_experts):
                tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = rand_w(
                    (moe_intermediate_size, hidden)
                )
                tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = rand_w(
                    (moe_intermediate_size, hidden)
                )
                tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = rand_w(
                    (hidden, moe_intermediate_size)
                )
        else:
            tensors[f"{p}.mlp.gate_proj.weight"] = rand_w((intermediate_size, hidden))
            tensors[f"{p}.mlp.up_proj.weight"] = rand_w((intermediate_size, hidden))
            tensors[f"{p}.mlp.down_proj.weight"] = rand_w((hidden, intermediate_size))

    conv.write_safetensors(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tok_json, _ = make_bytelevel_vocab(vocab_size)
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
    return cfg


def build_tiny_26b_a4b_checkpoint(
    out_dir: Path,
    *,
    seed: int = SEED_MOE,
    hidden: int = 128,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    n_global_kv_heads: int = 1,
    head_dim: int = 32,
    global_head_dim: int = 64,
    intermediate_size: int = 192,
    moe_intermediate_size: int = 64,
    num_experts: int = 8,
    top_k_experts: int = 2,
    vocab_size: int = 256,
    sliding_window: int = 16,
    final_logit_softcapping: float = 30.0,
) -> dict:
    """Create a tiny HF-layout 26B-A4B MoE BF16 checkpoint with fused experts + multimodal prefixes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    layer_types = ["sliding_attention"] * (n_layers - 1) + ["full_attention"]
    cfg: dict = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "eos_token_id": [EOS_TOKEN_ID, 106],
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "vocab_size": vocab_size,
            "bos_token_id": BOS_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "pad_token_id": PAD_TOKEN_ID,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "num_global_key_value_heads": n_global_kv_heads,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "attention_k_eq_v": True,
            "sliding_window": sliding_window,
            "final_logit_softcapping": final_logit_softcapping,
            "layer_types": layer_types,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                },
            },
            "enable_moe_block": True,
            "num_experts": num_experts,
            "top_k_experts": top_k_experts,
            "moe_intermediate_size": moe_intermediate_size,
            "intermediate_size": intermediate_size,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
        },
    }

    def rand_w(shape: Tuple[int, ...], scale: float = 0.08) -> Tuple[str, Tuple[int, ...], bytes]:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        return ("BF16", shape, conv.f32_to_bf16_bytes(arr))

    def rand_norm(dim: int) -> Tuple[str, Tuple[int, ...], bytes]:
        arr = (1.0 + rng.standard_normal((dim,)) * 0.05).astype(np.float32)
        return ("BF16", (dim,), conv.f32_to_bf16_bytes(arr))

    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {
        # Non-text tensors that must be stripped by convert_gemma4.py
        "model.vision_tower.patch_embed.weight": rand_w((4, 4)),
        "model.embed_vision.proj.weight": rand_w((4, 4)),
        "model.audio_tower.conv.weight": rand_w((4, 4)),
        "model.embed_audio.proj.weight": rand_w((4, 4)),
        "vision_tower.dummy.weight": rand_w((4, 4)),
        "multi_modal_projector.dummy.weight": rand_w((4, 4)),
        # Text tensors under model.language_model.
        "model.language_model.embed_tokens.weight": rand_w((vocab_size, hidden), scale=0.1),
        "model.language_model.norm.weight": rand_norm(hidden),
    }

    for l in range(n_layers):
        p = f"model.language_model.layers.{l}"
        is_global = layer_types[l] == "full_attention"
        hd = global_head_dim if is_global else head_dim
        kvh = n_global_kv_heads if is_global else n_kv_heads
        q_dim = n_heads * hd
        kv_dim = kvh * hd

        for ln_name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm_1",
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_2",
            "post_feedforward_layernorm",
        ):
            tensors[f"{p}.{ln_name}.weight"] = rand_norm(hidden)
        scalar = np.array([0.95 + 0.02 * l], dtype=np.float32)
        tensors[f"{p}.layer_scalar"] = ("BF16", (1,), conv.f32_to_bf16_bytes(scalar))

        tensors[f"{p}.self_attn.q_norm.weight"] = rand_norm(hd)
        tensors[f"{p}.self_attn.k_norm.weight"] = rand_norm(hd)
        tensors[f"{p}.self_attn.q_proj.weight"] = rand_w((q_dim, hidden))
        tensors[f"{p}.self_attn.k_proj.weight"] = rand_w((kv_dim, hidden))
        if not is_global:
            tensors[f"{p}.self_attn.v_proj.weight"] = rand_w((kv_dim, hidden))
        tensors[f"{p}.self_attn.o_proj.weight"] = rand_w((hidden, q_dim))

        tensors[f"{p}.mlp.gate_proj.weight"] = rand_w((intermediate_size, hidden))
        tensors[f"{p}.mlp.up_proj.weight"] = rand_w((intermediate_size, hidden))
        tensors[f"{p}.mlp.down_proj.weight"] = rand_w((hidden, intermediate_size))

        tensors[f"{p}.router.proj.weight"] = rand_w((num_experts, hidden), scale=0.2)
        tensors[f"{p}.router.scale"] = rand_norm(hidden)
        tensors[f"{p}.router.per_expert_scale"] = rand_norm(num_experts)

        tensors[f"{p}.experts.gate_up_proj"] = rand_w(
            (num_experts, 2 * moe_intermediate_size, hidden)
        )
        tensors[f"{p}.experts.down_proj"] = rand_w(
            (num_experts, hidden, moe_intermediate_size)
        )

    conv.write_safetensors(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tok_json, _ = make_bytelevel_vocab(vocab_size)
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
    return cfg


def load_weights_f32(model_dir: Path) -> Dict[str, np.ndarray]:
    """Load safetensors weights as float32, dequantizing int4-gs64 if `.scales` is present."""
    raw_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    for shard in conv.iter_input_shards(model_dir):
        with conv.SafetensorsReader(shard) as reader:
            for k in reader.keys():
                raw_tensors[k] = reader.read_raw(k)

    out: Dict[str, np.ndarray] = {}
    for k, (dtype, shape, raw) in raw_tensors.items():
        if k.endswith(".scales"):
            continue
        scales_key = f"{k}.scales"
        if scales_key in raw_tensors and dtype == "U8":
            q4 = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            _, s_shape, s_raw = raw_tensors[scales_key]
            scales = np.frombuffer(s_raw, dtype=np.float32).reshape(s_shape)
            O, rb = shape
            I = rb * 2
            lo = (q4 & 0x0F).astype(np.int32) - 8
            hi = (q4 >> 4).astype(np.int32) - 8
            q = np.empty((O, I), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
            ng = scales.shape[1]
            gs = conv.GROUP_SIZE
            # Match matmul_i4_grouped scaling
            w = np.empty((O, I), dtype=np.float32)
            for g in range(ng):
                base = g * gs
                end = min(base + gs, I)
                w[:, base:end] = q[:, base:end] * scales[:, g : g + 1]
            out[k] = w
        elif dtype == "BF16":
            out[k] = conv.bf16_bytes_to_f32(raw, shape)
        elif dtype == "F16":
            out[k] = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        elif dtype == "F32":
            out[k] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    return out


def rmsnorm_no_scale(x: np.ndarray, eps: float) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    ss = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ss + np.float32(eps))
    return (x_f32 * inv).astype(np.float32)


def gemma4_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Gemma4RMSNorm applies direct weight (not 1 + weight)."""
    return (rmsnorm_no_scale(x, eps) * w.astype(np.float32)).astype(np.float32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = np.float32(0.7978845608028654) * (x + np.float32(0.044715) * (x * x * x))
    return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c))).astype(np.float32)


def apply_rope(
    x: np.ndarray,
    pos: int,
    head_dim: int,
    theta: float,
    partial_rotary_factor: float = 1.0,
) -> np.ndarray:
    half = head_dim // 2
    rope_angles = int(partial_rotary_factor * half)
    idx = np.arange(half, dtype=np.float32)
    inv_freq = np.where(
        idx < rope_angles,
        np.float32(1.0) / (np.float32(theta) ** (np.float32(2.0) * idx / np.float32(head_dim))),
        np.float32(0.0),
    )
    angles = np.float32(pos) * inv_freq
    cs = np.cos(angles).astype(np.float32)
    sn = np.sin(angles).astype(np.float32)
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * cs - x1 * sn, x0 * sn + x1 * cs], axis=-1)


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def run_reference_forward(
    model_dir: Path, prompt_ids: Optional[List[int]] = None, n_greedy: int = N_GREEDY
) -> dict:
    """Run exact Gemma 4 reference forward pass (matching #36 spec) and save ref.json."""
    if prompt_ids is None:
        prompt_ids = [BOS_TOKEN_ID]
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if isinstance(cfg.get("text_config"), dict):
        merged = dict(cfg)
        for k, v in cfg["text_config"].items():
            merged.setdefault(k, v)
        cfg = merged
    w = load_weights_f32(model_dir)

    hidden = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    n_global_kv_heads = int(cfg.get("num_global_key_value_heads", n_kv_heads))
    head_dim = int(cfg["head_dim"])
    global_head_dim = int(cfg.get("global_head_dim", head_dim))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    sliding_window = int(cfg.get("sliding_window", 16))
    sliding_pattern = int(cfg.get("sliding_window_pattern", 4))
    layer_types = cfg.get("layer_types")
    attention_k_eq_v = bool(cfg.get("attention_k_eq_v", False))

    rope_params = cfg.get("rope_parameters", {})
    sliding_rp = rope_params.get("sliding_attention", {}) if isinstance(rope_params, dict) else {}
    full_rp = rope_params.get("full_attention", {}) if isinstance(rope_params, dict) else {}
    rope_theta = float(full_rp.get("rope_theta", cfg.get("rope_theta", 1000000.0)))
    rope_local = float(sliding_rp.get("rope_theta", cfg.get("rope_local_base_freq", 10000.0)))
    full_rotary_factor = float(full_rp.get("partial_rotary_factor", 1.0))
    sliding_rotary_factor = float(sliding_rp.get("partial_rotary_factor", 1.0))

    # Gemma 4 attention uses scaling=1.0 (qk_norm replaces 1/sqrt(head_dim))
    attn_cap = float(cfg.get("attn_logit_softcapping", 0.0))
    final_cap = float(cfg.get("final_logit_softcapping", 0.0))
    embed_scale = np.float32(math.sqrt(hidden))

    num_experts = int(cfg.get("num_experts", cfg.get("num_local_experts", 0)))
    top_k = int(cfg.get("top_k_experts", cfg.get("num_experts_per_tok", 2)))

    embed = w["model.embed_tokens.weight"]
    final_norm = w["model.norm.weight"]
    lm_head = w.get("lm_head.weight", embed)

    k_cache: List[List[np.ndarray]] = [[] for _ in range(n_layers)]
    v_cache: List[List[np.ndarray]] = [[] for _ in range(n_layers)]

    def step(tok_id: int, pos: int) -> np.ndarray:
        x = embed[tok_id] * embed_scale
        for l in range(n_layers):
            p = f"model.layers.{l}"
            if layer_types and l < len(layer_types):
                is_global = layer_types[l] == "full_attention"
            else:
                is_global = ((l + 1) % sliding_pattern) == 0

            hd = global_head_dim if is_global else head_dim
            kvh_count = n_global_kv_heads if is_global else n_kv_heads
            kv_group = n_heads // kvh_count

            xb = gemma4_rmsnorm(x, w[f"{p}.input_layernorm.weight"], eps)
            q = (xb @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(n_heads, hd)
            k_raw = (xb @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(kvh_count, hd)
            if attention_k_eq_v and is_global and f"{p}.self_attn.v_proj.weight" not in w:
                v_raw = k_raw
            else:
                v_raw = (xb @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(kvh_count, hd)

            q = gemma4_rmsnorm(q, w[f"{p}.self_attn.q_norm.weight"], eps)
            k = gemma4_rmsnorm(k_raw, w[f"{p}.self_attn.k_norm.weight"], eps)
            v = rmsnorm_no_scale(v_raw, eps)

            theta = rope_theta if is_global else rope_local
            rotary_factor = full_rotary_factor if is_global else sliding_rotary_factor
            q = apply_rope(q, pos, hd, theta, rotary_factor)
            k = apply_rope(k, pos, hd, theta, rotary_factor)

            k_cache[l].append(k)
            v_cache[l].append(v)

            start = 0 if is_global else max(0, pos - sliding_window + 1)
            ks = np.stack(k_cache[l][start : pos + 1], axis=0)  # [T, kvh_count, hd]
            vs = np.stack(v_cache[l][start : pos + 1], axis=0)

            attn_out = np.zeros((n_heads, hd), dtype=np.float32)
            for h in range(n_heads):
                kvh = h // kv_group
                scores = ks[:, kvh, :] @ q[h]
                if attn_cap > 0.0:
                    scores = np.float32(attn_cap) * np.tanh(scores / np.float32(attn_cap))
                probs = softmax(scores)
                attn_out[h] = probs @ vs[:, kvh, :]

            xb = attn_out.reshape(-1) @ w[f"{p}.self_attn.o_proj.weight"].T
            xb = gemma4_rmsnorm(xb, w[f"{p}.post_attention_layernorm.weight"], eps)
            x = x + xb

            res = x
            xb1 = gemma4_rmsnorm(res, w[f"{p}.pre_feedforward_layernorm.weight"], eps)
            g = xb1 @ w[f"{p}.mlp.gate_proj.weight"].T
            u = xb1 @ w[f"{p}.mlp.up_proj.weight"].T
            dense_out = (gelu_tanh(g) * u) @ w[f"{p}.mlp.down_proj.weight"].T

            if num_experts > 0:
                h1 = gemma4_rmsnorm(dense_out, w[f"{p}.post_feedforward_layernorm_1.weight"], eps)

                # Gemma4TextRouter
                r_in = (
                    rmsnorm_no_scale(res, eps)
                    * w[f"{p}.router.scale"]
                    * np.float32(1.0 / math.sqrt(hidden))
                )
                r_probs = softmax(r_in @ w[f"{p}.router.proj.weight"].T)
                top_idx = np.argsort(-r_probs, kind="stable")[:top_k]
                top_w = r_probs[top_idx]
                top_w = top_w / np.sum(top_w)
                top_w = top_w * w[f"{p}.router.per_expert_scale"][top_idx]

                xb2 = gemma4_rmsnorm(res, w[f"{p}.pre_feedforward_layernorm_2.weight"], eps)
                exp_out = np.zeros_like(res)
                for j, e in enumerate(top_idx):
                    eg = xb2 @ w[f"{p}.mlp.experts.{e}.gate_proj.weight"].T
                    eu = xb2 @ w[f"{p}.mlp.experts.{e}.up_proj.weight"].T
                    ed = (gelu_tanh(eg) * eu) @ w[f"{p}.mlp.experts.{e}.down_proj.weight"].T
                    exp_out += top_w[j] * ed
                h2 = gemma4_rmsnorm(exp_out, w[f"{p}.post_feedforward_layernorm_2.weight"], eps)
                ffw_out = gemma4_rmsnorm(h1 + h2, w[f"{p}.post_feedforward_layernorm.weight"], eps)
            else:
                ffw_out = gemma4_rmsnorm(dense_out, w[f"{p}.post_feedforward_layernorm.weight"], eps)

            x = res + ffw_out
            if f"{p}.layer_scalar" in w:
                x = x * w[f"{p}.layer_scalar"][0]

        xb = gemma4_rmsnorm(x, final_norm, eps)
        logits = xb @ lm_head.T
        if final_cap > 0.0:
            logits = np.float32(final_cap) * np.tanh(logits / np.float32(final_cap))
        return logits.astype(np.float32)

    step0_logits: Optional[np.ndarray] = None
    pos = 0
    for tid in prompt_ids:
        logits = step(tid, pos)
        if pos == 0:
            step0_logits = logits.copy()
        pos += 1

    assert step0_logits is not None
    greedy_ids: List[int] = []
    cur = int(np.argmax(logits))
    for _ in range(n_greedy):
        greedy_ids.append(cur)
        logits = step(cur, pos)
        cur = int(np.argmax(logits))
        pos += 1

    ref = {
        "prompt_ids": prompt_ids,
        "step0_logits": [float(v) for v in step0_logits.tolist()],
        "greedy_ids": greedy_ids,
    }
    (model_dir / "ref.json").write_text(json.dumps(ref), encoding="utf-8")
    return ref


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def parse_engine_dump(dump_path: Path, vocab_size: int) -> Tuple[np.ndarray, Optional[List[int]]]:
    raw = dump_path.read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, dict):
            logits = np.array(obj["step0_logits"], dtype=np.float32)
            gids = obj.get("greedy_ids")
            return logits, [int(x) for x in gids] if gids is not None else None
        if isinstance(obj, list):
            return np.array(obj, dtype=np.float32), None
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    logits = np.frombuffer(raw, dtype=np.float32)
    if logits.size != vocab_size:
        raise AssertionError(f"Unexpected dump size {logits.size} != {vocab_size}")
    return logits.copy(), None


class Gemma4OracleTests(unittest.TestCase):
    def tearDown(self) -> None:
        self.assertLess(peak_rss_gb(), 4.5, "Peak RSS exceeded 4.5 GB guardrail")

    def _dir_size_mb(self, path: Path) -> float:
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024.0 * 1024.0)

    def _verify_c_engine(self, model_dir: Path, ref: dict) -> None:
        if not ENGINE_BIN.is_file():
            return
        with tempfile.TemporaryDirectory(prefix="gemma4_dump_") as tmp:
            dump_path = Path(tmp) / "dump.json"
            tokens_path = Path(tmp) / "tokens.json"
            res = subprocess.run(
                [
                    str(ENGINE_BIN),
                    "--model",
                    str(model_dir),
                    "--prompt",
                    "<bos>",
                    "--greedy",
                    str(N_GREEDY),
                    "--dump-logits",
                    str(dump_path),
                    "--dump-tokens",
                    str(tokens_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"c/gemma4 failed ({res.returncode}):\nstdout={res.stdout}\nstderr={res.stderr}",
            )
            c_logits, c_ids = parse_engine_dump(dump_path, len(ref["step0_logits"]))
            ref_logits = np.array(ref["step0_logits"], dtype=np.float32)
            cos = cosine_similarity(c_logits, ref_logits)
            self.assertGreater(cos, 0.999, f"Step-0 logits cosine similarity too low: {cos}")
            self.assertTrue(
                tokens_path.is_file() or c_ids is not None,
                f"--dump-tokens did not produce {tokens_path}",
            )
            if tokens_path.is_file():
                c_ids = [int(x) for x in json.loads(tokens_path.read_text(encoding="utf-8"))]
            self.assertIsNotNone(c_ids, "Expected generated token IDs from c/gemma4")
            self.assertEqual(
                c_ids,
                ref["greedy_ids"][:N_GREEDY],
                "32/32 greedy token-exact parity mismatch",
            )

    def test_int4_gs64_quant_roundtrip(self) -> None:
        rng = np.random.default_rng(12345)
        O, I = 64, 130  # non-multiple of 64 to test padding/tail
        w = (rng.standard_normal((O, I)) * 0.5).astype(np.float32)
        q4, scales = conv.quant_int4_grouped(w, gs=64)
        self.assertEqual(q4.dtype, np.uint8)
        self.assertEqual(q4.shape, (O, (I + 1) // 2))
        self.assertEqual(scales.dtype, np.float32)
        self.assertEqual(scales.shape, (O, (I + 63) // 64))

        # Verify matmul_i4_grouped equivalence
        x = rng.standard_normal((I,)).astype(np.float32)
        y_q = np.zeros((O,), dtype=np.float32)
        for o in range(O):
            acc = 0.0
            for g in range((I + 63) // 64):
                base = g * 64
                end = min(base + 64, I)
                sc = float(scales[o, g])
                sub = 0.0
                for i in range(base, end):
                    byte = int(q4[o, i >> 1])
                    nib = (byte >> ((i & 1) * 4)) & 0xF
                    sub += float(x[i]) * float(nib - 8)
                acc += sub * sc
            y_q[o] = acc
        y_ref = w @ x
        self.assertGreater(cosine_similarity(y_q, y_ref), 0.99)

    def test_dense_bf16_oracle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemma4_dense_") as tmp:
            mdir = Path(tmp) / "dense_bf16"
            build_tiny_gemma4_checkpoint(mdir, moe=False, seed=SEED_DENSE)
            self.assertLess(self._dir_size_mb(mdir), 50.0)
            ref = run_reference_forward(mdir)
            self.assertEqual(len(ref["step0_logits"]), 256)
            self.assertEqual(len(ref["greedy_ids"]), N_GREEDY)
            self._verify_c_engine(mdir, ref)

    def test_moe_bf16_and_int4_gs64_oracle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemma4_moe_") as tmp:
            bf16_dir = Path(tmp) / "moe_bf16"
            i4_dir = Path(tmp) / "moe_int4_gs64"
            build_tiny_gemma4_checkpoint(bf16_dir, moe=True, seed=SEED_MOE)
            self.assertLess(self._dir_size_mb(bf16_dir), 50.0)

            ref_bf16 = run_reference_forward(bf16_dir)
            self.assertEqual(len(ref_bf16["step0_logits"]), 256)
            self.assertEqual(len(ref_bf16["greedy_ids"]), N_GREEDY)
            self._verify_c_engine(bf16_dir, ref_bf16)

            stats = conv.convert_checkpoint(bf16_dir, i4_dir, quant="int4-gs64")
            self.assertEqual(stats["quantized_tensors"], 4 * 8 * 3)
            self.assertLess(self._dir_size_mb(i4_dir), 50.0)

            ref_i4 = run_reference_forward(i4_dir)
            cos_quant = cosine_similarity(
                np.array(ref_bf16["step0_logits"], dtype=np.float32),
                np.array(ref_i4["step0_logits"], dtype=np.float32),
            )
            self.assertGreater(cos_quant, 0.95, f"int4-gs64 vs bf16 cosine too low: {cos_quant}")
            self._verify_c_engine(i4_dir, ref_i4)

    def test_fp16_conversion_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemma4_fp16_") as tmp:
            bf16_dir = Path(tmp) / "dense_bf16"
            fp16_dir = Path(tmp) / "dense_fp16"
            build_tiny_gemma4_checkpoint(bf16_dir, moe=False, seed=SEED_DENSE)
            res = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "convert_gemma4.py"),
                    "--model",
                    str(bf16_dir),
                    "--out",
                    str(fp16_dir),
                    "--quant",
                    "fp16",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            ref = run_reference_forward(fp16_dir)
            self.assertEqual(len(ref["step0_logits"]), 256)
            self.assertEqual(len(ref["greedy_ids"]), N_GREEDY)
            self._verify_c_engine(fp16_dir, ref)

    def test_26b_a4b_moe_conversion_and_oracle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemma4_26b_") as tmp:
            hf_dir = Path(tmp) / "hf_26b_a4b"
            bf16_dir = Path(tmp) / "converted_bf16"
            i4_dir = Path(tmp) / "converted_int4_gs64"
            build_tiny_26b_a4b_checkpoint(hf_dir, seed=SEED_MOE)

            # Convert passthrough BF16 (strips multimodal, splits fused experts)
            stats_bf16 = conv.convert_checkpoint(hf_dir, bf16_dir, quant="none")
            self.assertEqual(stats_bf16["quantized_tensors"], 0)
            self.assertLess(peak_rss_gb(), 2.0)

            with conv.SafetensorsReader(bf16_dir / "model.safetensors") as r:
                keys = set(r.keys())
                for k in keys:
                    self.assertFalse(k.startswith(conv.NON_TEXT_PREFIXES), f"Unstripped key: {k}")
                    self.assertFalse(k.startswith("model.language_model."), f"Unstripped prefix: {k}")
                self.assertIn("model.layers.0.router.proj.weight", keys)
                self.assertIn("model.layers.0.router.scale", keys)
                self.assertIn("model.layers.0.router.per_expert_scale", keys)
                self.assertIn("model.layers.0.mlp.gate_proj.weight", keys)
                self.assertIn("model.layers.0.layer_scalar", keys)
                self.assertIn("model.layers.0.pre_feedforward_layernorm_2.weight", keys)
                self.assertIn("model.layers.0.post_feedforward_layernorm_1.weight", keys)
                self.assertIn("model.layers.0.post_feedforward_layernorm_2.weight", keys)
                self.assertIn("model.layers.0.mlp.experts.0.gate_proj.weight", keys)
                self.assertIn("model.layers.0.mlp.experts.0.up_proj.weight", keys)
                self.assertIn("model.layers.0.mlp.experts.0.down_proj.weight", keys)
                self.assertNotIn("model.layers.3.self_attn.v_proj.weight", keys)

            cfg_out = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_out["num_experts"], 8)
            self.assertEqual(cfg_out["top_k_experts"], 2)
            self.assertEqual(cfg_out["num_global_key_value_heads"], 1)
            self.assertTrue(cfg_out["attention_k_eq_v"])

            ref_bf16 = run_reference_forward(bf16_dir)
            self.assertEqual(len(ref_bf16["step0_logits"]), 256)
            self.assertEqual(len(ref_bf16["greedy_ids"]), N_GREEDY)
            self._verify_c_engine(bf16_dir, ref_bf16)

            # Convert to int4-gs64
            stats_i4 = conv.convert_checkpoint(hf_dir, i4_dir, quant="int4-gs64")
            self.assertEqual(stats_i4["quantized_tensors"], 4 * 8 * 3)
            self.assertLess(peak_rss_gb(), 2.0)

            ref_i4 = run_reference_forward(i4_dir)
            cos_quant = cosine_similarity(
                np.array(ref_bf16["step0_logits"], dtype=np.float32),
                np.array(ref_i4["step0_logits"], dtype=np.float32),
            )
            self.assertGreater(cos_quant, 0.95, f"26B-A4B int4-gs64 vs bf16 cosine too low: {cos_quant}")
            self._verify_c_engine(i4_dir, ref_i4)


if __name__ == "__main__":
    unittest.main()
