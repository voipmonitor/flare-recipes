# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for fail-closed standalone Hugging Face BVT (PAIR8K) loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperflare_recipes.components.bvt_moe import (
    detect_bvt_checkpoint,
    estimate_bvt_rank_bytes,
)


def _write_fake_bvt_checkpoint(
    root: Path,
    *,
    layers: tuple[int, ...] = (3, 4),
    tp_degree: int = 2,
    omit_file_for: tuple[int, int] | None = None,
    fmt: str = "bvt_v33_pair8k",
    codebook: str = "e4m3_pair8k",
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "glm_loop",
        "quantization_config": {
            "quant_method": "bvt",
            "format": fmt,
            "codebook": codebook,
            "tp_degree": tp_degree,
            "bvt_manifest": "bvt_manifest.json",
            "pair8k_lut_sha256": "a" * 64,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    shards = []
    for li in layers:
        for rk in range(tp_degree):
            fname = f"bvt_layer_{li:02d}_r{rk}.safetensors"
            if omit_file_for != (li, rk):
                (root / fname).write_bytes(b"0" * 128)
            prefix = f"model.layers.{li}.mlp.bvt_tp{tp_degree}_r{rk}"
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": {
                        k: f"{prefix}.{k}"
                        for k in (
                            "w1_codes",
                            "w1_expert_offsets",
                            "w1_expert_rates",
                            "w1_row_scales",
                            "w2_codes",
                            "w2_expert_offsets",
                            "w2_expert_rates",
                            "w2_row_scales",
                            "pair8k_lut_u16",
                        )
                    },
                    "meta": {
                        "num_experts": 16,
                        "hidden_in": 512,
                        "intermediate": 128,
                        "clamp_scale": 0.0,
                        "byte_ledger": {
                            "total_resident_bytes": 1024,
                            "lut_bytes": 8192,
                        },
                    },
                }
            )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "format": fmt,
        "codebook": codebook,
        "tp_degree": tp_degree,
        "layers": list(layers),
        "ranks": list(range(tp_degree)),
        "pair8k_lut_sha256": "a" * 64,
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_non_bvt_checkpoint_returns_none(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp8"}}),
        encoding="utf-8",
    )
    assert detect_bvt_checkpoint(tmp_path) is None


def test_missing_manifest_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "bvt"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="bvt_manifest.json"):
        detect_bvt_checkpoint(tmp_path)


def test_missing_layer_or_shard_file_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path / "missing_layer", layers=(3,), tp_degree=2)
    with pytest.raises(FileNotFoundError, match="layer=4"):
        detect_bvt_checkpoint(
            tmp_path / "missing_layer", expected_layers=(3, 4), world_size=2
        )

    _write_fake_bvt_checkpoint(
        tmp_path / "missing_file", layers=(3, 4), tp_degree=2, omit_file_for=(4, 1)
    )
    with pytest.raises(FileNotFoundError, match="bvt_layer_04_r1.safetensors"):
        detect_bvt_checkpoint(
            tmp_path / "missing_file", expected_layers=(3, 4), world_size=2
        )


def test_tp_degree_mismatch_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, layers=(3, 4), tp_degree=4)
    with pytest.raises(ValueError, match="tp_degree=4"):
        detect_bvt_checkpoint(tmp_path, expected_layers=(3, 4), world_size=2)


def test_unsupported_format_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(
        tmp_path, fmt="bvt_v99_unknown", codebook="unknown_cb", tp_degree=2
    )
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(tmp_path, world_size=2)


def test_valid_pair8k_checkpoint_and_byte_estimate(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, layers=(3, 4), tp_degree=2)
    src = detect_bvt_checkpoint(tmp_path, expected_layers=(3, 4), world_size=2)
    assert src is not None
    assert src.tp_degree == 2
    assert src.layers == (3, 4)
    assert src.lut_sha256 == "a" * 64
    assert len(src.manifest_sha256) == 64
    assert estimate_bvt_rank_bytes(src, rank=0) == 2 * (1024 + 8192)
    assert src.require_shard(3, 0).meta.get("w2_output_h512_fused", False) is False


def test_general_codebook_contract_v1(tmp_path: Path) -> None:
    root = tmp_path / "custom_cb"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "b" * 64
    cfg = {
        "model_type": "nemotron_h",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v33_pair8k",
            "codebook": "custom_kmeans_v2",
            "tp_degree": 1,
            "bvt_manifest": "bvt_manifest.json",
            "lut": {
                "tensor_name": "codebook_lut_u16",
                "lut_entries": 4096,
                "num_luts": 8,
                "sign_xor_mode": "none",
                "sha256": lut_sha,
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "bvt_layer_00_r0.safetensors").write_bytes(b"0" * 64)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v33_pair8k",
        "codebook": "custom_kmeans_v2",
        "tp_degree": 1,
        "layers": [0],
        "ranks": [0],
        "lut": cfg["quantization_config"]["lut"],
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"model.layers.0.mlp.bvt_tp1_r0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                "meta": {
                    "num_experts": 16,
                    "hidden_in": 512,
                    "intermediate": 128,
                    "activation": "relu2",
                    "clamp_scale": 16.0,
                    "lut": cfg["quantization_config"]["lut"],
                    "byte_ledger": {"total_resident_bytes": 2048, "lut_bytes": 65536},
                },
            }
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=1)
    assert src is not None
    assert src.codec_contract == "bvt_pair_e4m3_v1"
    assert src.codebook == "custom_kmeans_v2"
    assert src.lut_sha256 == lut_sha
    assert estimate_bvt_rank_bytes(src, rank=0) == 2048 + 65536


def test_unknown_codec_contract_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, tp_degree=1)
    m_path = tmp_path / "bvt_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["codec_contract"] = "bvt_unknown_v9"
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(tmp_path, world_size=1)


def test_top_level_manifest_defaults_propagate_to_shards(tmp_path: Path) -> None:
    root = tmp_path / "top_level_meta"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "c" * 64
    cfg = {
        "model_type": "glm_loop",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 1,
            "bvt_manifest": "bvt_manifest.json",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for li in (0, 1):
        (root / f"bvt_layer_{li:02d}_r0.safetensors").write_bytes(b"0" * 64)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "tp_degree": 1,
        "hidden_in": 6144,
        "intermediate": 512,
        "num_experts": 256,
        "activation": "relu2",
        "clamp_scale": 16.0,
        "apply_h128_in": False,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "dtype": "e4m3x2",
            "lut_entries": 4096,
            "num_luts": 8,
            "sign_xor_mode": "pair_msb",
            "sha256": lut_sha,
        },
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"l0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                # Omit activation / clamp_scale / lut / apply_h128_* at shard level.
                "meta": {"byte_ledger": {"total_resident_bytes": 1000}},
            },
            {
                "layer": 1,
                "rank": 0,
                "file": "bvt_layer_01_r0.safetensors",
                "key_mapping": {
                    k: f"l1.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                # Shard-level override takes precedence over top-level defaults.
                "meta": {
                    "clamp_scale": 0.0,
                    "lut": {"sign_xor_mode": "none"},
                    "byte_ledger": {"total_resident_bytes": 2000},
                },
            },
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(0, 1), world_size=1)
    assert src is not None
    m0 = src.resolve_shard_meta(src.require_shard(0, 0))
    m1 = src.resolve_shard_meta(src.require_shard(1, 0))
    assert m0["activation"] == "relu2"
    assert m0["clamp_scale"] == 16.0
    assert m0["apply_h128_in"] is False
    assert m0["apply_h128_mid"] is True
    assert m0["w2_output_h512_fused"] is False
    assert m0["lut"]["lut_entries"] == 4096
    assert m0["lut"]["num_luts"] == 8
    assert m0["lut"]["sign_xor_mode"] == "pair_msb"
    assert m0["lut"]["sha256"] == lut_sha
    assert m1["activation"] == "relu2"
    assert m1["clamp_scale"] == 0.0
    assert m1["lut"]["sign_xor_mode"] == "none"
    assert m1["lut"]["sha256"] == lut_sha
    # lut_bytes omitted in byte_ledger -> computed as 4096 * 2 * 8 = 65536 per layer.
    assert estimate_bvt_rank_bytes(src, rank=0) == (1000 + 65536) + (2000 + 65536)


def test_hyb_int8_contract_and_metadata_propagation(tmp_path: Path) -> None:
    root = tmp_path / "hyb_int8_ckpt"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "ec42bc5c6c6898350a8e83744d0d9cb9bb51ca7fd7b904ea600035bdc7c9ba4a"
    cfg = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_int8_v1",
            "format": "bvt_v5_n32k64",
            "codebook": "hyb_int8",
            "codec_token": "HYB-INT8",
            "alphabet": "int8",
            "row_scale_domain": "unit_rms_fp16",
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": "hash_msb_d2",
            "lut_plane1_rms": "33.41075522",
            "lut_plane1_sha256": lut_sha,
            "tp_degree": 2,
            "bvt_manifest": "bvt_manifest.json",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shards = []
    for rk in range(2):
        fname = f"bvt_layer_03_r{rk}.safetensors"
        (root / fname).write_bytes(b"0" * 64)
        shards.append(
            {
                "layer": 3,
                "rank": rk,
                "file": fname,
                "key_mapping": {
                    k: f"l3_r{rk}.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                "meta": {
                    "byte_ledger": {"total_resident_bytes": 4096},
                },
            }
        )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_int8_v1",
        "format": "bvt_v5_n32k64",
        "codebook": "hyb_int8",
        "codec_token": "HYB-INT8",
        "alphabet": "int8",
        "row_scale_domain": "unit_rms_fp16",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": [0, 1, 3, 5, 6, 7],
        "rate_k_step": [3, 4, 5, 6, 7, 8],
        "rate_s_bits": [11, 11, 11, 10, 9, 8],
        "lut_plane1_rms": "33.41075522",
        "lut_plane1_sha256": lut_sha,
        "lut": {
            "name": "P1_INT8_8K_D2",
            "alphabet": "int8",
            "n_entries": 4096,
            "rms": 33.41075522,
            "raw_u16_sha256": lut_sha,
        },
        "tp_degree": 2,
        "layers": [3],
        "ranks": [0, 1],
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(3,), world_size=2)
    assert src is not None
    assert src.codec_contract == "bvt_pair_int8_v1"
    assert src.lut_sha256 == lut_sha
    resolved = src.resolve_shard_meta(src.require_shard(3, 0))
    assert resolved["codec_token"] == "HYB-INT8"
    assert resolved["alphabet"] == "int8"
    assert resolved["row_scale_domain"] == "unit_rms_fp16"
    assert resolved["lut_plane1_rms"] == "33.41075522"
    assert resolved["tile_layout"] == "hyb_n32k64"
    assert resolved["sign_xor_mode"] == "hash_msb_d2"
    assert estimate_bvt_rank_bytes(src, rank=0) == 4096 + 8192

    # DeepSeek V4.1 ModelConfig.from_dict accepts both bvt_pair_e4m3_v1 and bvt_pair_int8_v1.
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    ds41_text = dict(
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        vocab_size=129280,
        moe_intermediate_size=2304,
        n_routed_experts=384,
        n_shared_experts=1,
        num_experts_per_tok=6,
        scoring_func="sqrtsoftplus",
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        hc_mult=4,
        sliding_window=128,
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        compress_ratios=[0] * 2 + [2] * 18 + [1] * 20 + [0] * 3,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=20,
        num_nextn_predict_layers=3,
        dspark_block_size=5,
        dspark_noise_token_id=128799,
        dspark_target_layer_ids=[37, 38, 39],
        dspark_markov_rank=256,
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
    )
    for contract in ("bvt_pair_e4m3_v1", "bvt_pair_int8_v1"):
        mc = ModelConfig.from_dict(
            {
                "model_type": "deepseek_v41",
                "architectures": ["DeepseekV41ForCausalLM"],
                "text_config": ds41_text,
                "quantization_config": {
                    "quant_method": "bvt",
                    "codec_contract": contract,
                },
            }
        )
        assert mc.quantization["codec_contract"] == contract
    with pytest.raises(ValueError, match="Unsupported DeepSeek V4.1 BVT codec_contract"):
        ModelConfig.from_dict(
            {
                "model_type": "deepseek_v41",
                "architectures": ["DeepseekV41ForCausalLM"],
                "text_config": ds41_text,
                "quantization_config": {
                    "quant_method": "bvt",
                    "codec_contract": "bvt_bad_v9",
                },
            }
        )


def test_kimi31_bvt_pair_int8_config_and_detection(tmp_path: Path) -> None:
    from ignition.declaration import Checkpoint
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3.config import ModelConfig as KimiModelConfig
    from hyperflare_recipes.recipes.kimi3.recipe import (
        Kimi3Checkpoint,
        Kimi3Parameters,
        _NATIVE_CHECKPOINT,
        _inspect_replacement,
    )

    full_layers = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93]
    kda_layers = [i for i in range(1, 94) if i not in full_layers]
    kimi_raw = {
        "model_type": "kimi_k31",
        "architectures": ["KimiK31ForConditionalGeneration"],
        "media_placeholder_token_id": 163605,
        "image_placeholder": "<|kimi_image_placeholder|>",
        "vision_config": {
            "vt_hidden_size": 1024,
            "vt_intermediate_size": 4096,
            "vt_num_attention_heads": 12,
            "vt_num_hidden_layers": 27,
            "qkv_hidden_size": 1536,
            "patch_size": 14,
            "norm_type": "rmsnorm",
            "mlp_type": "mlp2",
            "activation_func": "gelu_pytorch_tanh",
            "attn_bias": False,
            "linear_bias": False,
            "patch_embed_proj_bias": False,
            "init_pos_emb_height": 64,
            "init_pos_emb_width": 64,
            "init_pos_emb_time": 4,
            "pos_emb_type": "divided_fixed",
            "pos_emb_interpolation_mode": "bilinear",
            "merge_kernel_size": [2, 2],
            "merge_type": "sd2_tpool",
            "mm_projector_type": "patchmergerv2",
            "mm_hidden_size": 1024,
            "text_hidden_size": 7168,
            "projector_hidden_act": "gelu",
            "projector_ln_eps": 1e-5,
        },
        "text_config": {
            "model_type": "kimi_linear",
            "hidden_act": "situ",
            "activation_situ_beta": 4.0,
            "activation_situ_linear_beta": 25.0,
            "mla_use_nope": True,
            "mla_use_output_gate": True,
            "latent_moe_use_norm": True,
            "moe_renormalize": True,
            "moe_router_activation_func": "sigmoid",
            "num_expert_group": 1,
            "topk_group": 1,
            "topk_method": "noaux_tc",
            "moe_layer_freq": 1,
            "num_nextn_predict_layers": 0,
            "tie_word_embeddings": False,
            "hidden_size": 7168,
            "vocab_size": 163840,
            "num_hidden_layers": 93,
            "first_k_dense_replace": 1,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "intermediate_size": 33792,
            "moe_intermediate_size": 3072,
            "routed_expert_hidden_size": 3584,
            "num_experts": 896,
            "num_shared_experts": 2,
            "num_experts_per_token": 16,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_theta": 50000.0,
            "scoring_func": "sigmoid",
            "routed_scaling_factor": 2.827,
            "attn_res_block_size": 12,
            "linear_attn_config": {
                "head_dim": 128,
                "num_heads": 64,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
                "gate_lower_bound": -5.0,
                "kda_layers": kda_layers,
                "full_attn_layers": full_layers,
            },
            "dsa_config": {
                "index_num_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "index_rope_dim": 0,
                "index_k_norm_type": "layernorm",
                "index_topk_freq": 1,
                "index_skip_topk_offset": 1,
                "dsa_layers": full_layers,
            },
            "quantization_config": {
                "quant_method": "bvt",
                "codec_contract": "bvt_pair_int8_v1",
                "format": "bvt_v5_n32k64",
                "codebook": "hyb_int8",
                "alphabet": "int8",
                "tp_degree": 8,
                "bvt_manifest": "bvt_manifest.json",
            },
        },
    }
    mc = KimiModelConfig.from_dict(kimi_raw)
    for ws in (8, 16):
        mc.validate_shard(TensorParallelShard(rank=0, world_size=ws))
    assert mc.projection_format("language_model.model.layers.1.block_sparse_moe.experts.0.w1") == "bvt"
    assert mc.projection_format("language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj") == "bf16"

    root = tmp_path / "kimi31_bvt5"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(kimi_raw), encoding="utf-8")
    (root / "base.safetensors").write_bytes(b"1" * 512)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.model.embed_tokens.weight": "base.safetensors"}}),
        encoding="utf-8",
    )
    shards = []
    for li in (1, 2):
        for rk in range(8):
            fname = f"bvt_l{li:02d}_r{rk}.safetensors"
            (root / fname).write_bytes(b"0" * 256)
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": {
                        k: k
                        for k in (
                            "w1_codes",
                            "w1_expert_offsets",
                            "w1_expert_rates",
                            "w1_row_scales",
                            "w2_codes",
                            "w2_expert_offsets",
                            "w2_expert_rates",
                            "w2_row_scales",
                            "pair8k_lut_u16",
                        )
                    },
                    "meta": {
                        "activation": "situ",
                        "byte_ledger": {"total_resident_bytes": 2048, "lut_bytes": 8192},
                    },
                }
            )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_int8_v1",
        "format": "bvt_v5_n32k64",
        "codebook": "hyb_int8",
        "alphabet": "int8",
        "activation": "situ",
        "activation_quant": "per_token_int8",
        "tp_degree": 8,
        "layers": [1, 2],
        "ranks": list(range(8)),
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    src = detect_bvt_checkpoint(root, expected_layers=(1, 2), world_size=8)
    assert src is not None
    assert src.codec_contract == "bvt_pair_int8_v1"
    assert src.tp_degree == 8
    assert src.manifest_defaults.get("activation") == "situ"

    rep = Checkpoint(
        alias="kimi31-bvt5-test",
        repository=str(root),
        revision="local",
        architecture="KimiK31ForConditionalGeneration",
        stored_bytes=512,
        device_bytes=512,
        draft_bytes=1024,
    )
    inspected = _inspect_replacement(root, rep, native=_NATIVE_CHECKPOINT)
    assert isinstance(inspected, Kimi3Checkpoint)
    assert inspected.bvt_tp_degree == 8
    assert inspected.stored_bytes == 512 + 16 * 256
    assert inspected.device_bytes == 512 + 16 * (2048 + 8192) + 1024
    params = Kimi3Parameters()
    ctx = ParameterContext(checkpoint=inspected, gpus=(), root=params)
    assert params.filter_world_sizes((4, 8, 16), ctx) == (8,)
