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
        # Gemma RMSNorm applies (1.0 + weight), so small zero-centered weights
        arr = (rng.standard_normal((dim,)) * 0.05).astype(np.float32)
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
        tensors[f"{p}.self_attn.q_norm.weight"] = rand_norm(head_dim)
        tensors[f"{p}.self_attn.k_norm.weight"] = rand_norm(head_dim)
        tensors[f"{p}.self_attn.q_proj.weight"] = rand_w((q_dim, hidden))
        tensors[f"{p}.self_attn.k_proj.weight"] = rand_w((kv_dim, hidden))
        tensors[f"{p}.self_attn.v_proj.weight"] = rand_w((kv_dim, hidden))
        tensors[f"{p}.self_attn.o_proj.weight"] = rand_w((hidden, q_dim))

        if moe:
            tensors[f"{p}.mlp.gate.weight"] = rand_w((num_local_experts, hidden), scale=0.2)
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


def gemma_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    ss = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ss + np.float32(eps))
    return (x_f32 * inv * (1.0 + w.astype(np.float32))).astype(np.float32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = np.float32(0.7978845608028654) * (x + np.float32(0.044715) * (x * x * x))
    return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c))).astype(np.float32)


def apply_rope(x: np.ndarray, pos: int, head_dim: int, theta: float) -> np.ndarray:
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float32)
    inv_freq = np.float32(1.0) / (np.float32(theta) ** (np.float32(2.0) * idx / np.float32(head_dim)))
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
    """Run exact Gemma 4 reference forward pass and save ref.json."""
    if prompt_ids is None:
        prompt_ids = [BOS_TOKEN_ID]
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    w = load_weights_f32(model_dir)

    hidden = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    sliding_window = int(cfg.get("sliding_window", 16))
    sliding_pattern = int(cfg.get("sliding_window_pattern", 4))
    layer_types = cfg.get("layer_types")
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    rope_local = float(cfg.get("rope_local_base_freq", 10000.0))
    q_scalar = float(cfg.get("query_pre_attn_scalar", head_dim))
    attn_scale = np.float32(1.0 / math.sqrt(q_scalar))
    attn_cap = float(cfg.get("attn_logit_softcapping", 0.0))
    final_cap = float(cfg.get("final_logit_softcapping", 0.0))
    embed_scale = np.float32(math.sqrt(hidden))
    kv_group = n_heads // n_kv_heads

    num_experts = int(cfg.get("num_local_experts", cfg.get("num_experts", 0)))
    top_k = int(cfg.get("num_experts_per_tok", 2))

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

            xb = gemma_rmsnorm(x, w[f"{p}.input_layernorm.weight"], eps)
            q = (xb @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(n_heads, head_dim)
            k = (xb @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(n_kv_heads, head_dim)
            v = (xb @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(n_kv_heads, head_dim)

            q = gemma_rmsnorm(q, w[f"{p}.self_attn.q_norm.weight"], eps)
            k = gemma_rmsnorm(k, w[f"{p}.self_attn.k_norm.weight"], eps)

            theta = rope_theta if is_global else rope_local
            q = apply_rope(q, pos, head_dim, theta)
            k = apply_rope(k, pos, head_dim, theta)

            k_cache[l].append(k)
            v_cache[l].append(v)

            start = 0 if is_global else max(0, pos - sliding_window + 1)
            ks = np.stack(k_cache[l][start : pos + 1], axis=0)  # [T, n_kv_heads, head_dim]
            vs = np.stack(v_cache[l][start : pos + 1], axis=0)

            attn_out = np.zeros((n_heads, head_dim), dtype=np.float32)
            for h in range(n_heads):
                kvh = h // kv_group
                scores = (ks[:, kvh, :] @ q[h]) * attn_scale
                if attn_cap > 0.0:
                    scores = np.float32(attn_cap) * np.tanh(scores / np.float32(attn_cap))
                probs = softmax(scores)
                attn_out[h] = probs @ vs[:, kvh, :]

            xb = attn_out.reshape(-1) @ w[f"{p}.self_attn.o_proj.weight"].T
            xb = gemma_rmsnorm(xb, w[f"{p}.post_attention_layernorm.weight"], eps)
            x = x + xb

            xb = gemma_rmsnorm(x, w[f"{p}.pre_feedforward_layernorm.weight"], eps)
            if num_experts > 0:
                router_logits = xb @ w[f"{p}.mlp.gate.weight"].T
                r_probs = softmax(router_logits)
                top_idx = np.argsort(-r_probs, kind="stable")[:top_k]
                top_w = r_probs[top_idx]
                top_w = top_w / np.sum(top_w)
                mlp_out = np.zeros_like(x)
                for j, e in enumerate(top_idx):
                    eg = xb @ w[f"{p}.mlp.experts.{e}.gate_proj.weight"].T
                    eu = xb @ w[f"{p}.mlp.experts.{e}.up_proj.weight"].T
                    ed = (gelu_tanh(eg) * eu) @ w[f"{p}.mlp.experts.{e}.down_proj.weight"].T
                    mlp_out += top_w[j] * ed
            else:
                g = xb @ w[f"{p}.mlp.gate_proj.weight"].T
                u = xb @ w[f"{p}.mlp.up_proj.weight"].T
                mlp_out = (gelu_tanh(g) * u) @ w[f"{p}.mlp.down_proj.weight"].T

            xb = gemma_rmsnorm(mlp_out, w[f"{p}.post_feedforward_layernorm.weight"], eps)
            x = x + xb

        xb = gemma_rmsnorm(x, final_norm, eps)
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


if __name__ == "__main__":
    unittest.main()
