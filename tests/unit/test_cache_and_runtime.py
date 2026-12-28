# SPDX-License-Identifier: Apache-2.0
"""Unit & multi-process tests for S3 .neff cache, POSIX SHM 5-stage pipeline, NxDI, KV/MoE tiering, & training."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nki_box.cache import (
    CacheIntegrityError,
    InMemoryObjectStore,
    LocalFsObjectStore,
    NeffCacheDescriptor,
    NeffCacheHydrator,
    build_neff_cache_key,
    canonicalize_jcs,
    strip_non_semantic_compiler_flags,
)
from nki_box.contracts.archetype import ArchetypeKind, AttentionVariant, ModelMetadata, QuantFormat
from nki_box.contracts.hardware import ChipCoord, SiliconGen
from nki_box.contracts.kernel import AllocatorMode
from nki_box.contracts.placement import (
    PoolRole,
    PPTransportKind,
    SliceAllocation,
    StagePlacement,
)
from nki_box.runtime import (
    ErgoTrainingMode,
    ExpertTieringManager,
    HostRamKvOffloader,
    KvBlockKey,
    MultiStageShmPipeline,
    build_ergo_training_config,
    build_nxdi_neuron_config,
    build_slice_launch_plan,
    compute_prefix_block_hashes,
    compute_young_daly_interval,
    reference_stage_pipeline,
)


def _sample_descriptor(**overrides: object) -> NeffCacheDescriptor:
    base: dict[str, object] = {
        "model_id": "deepseek-ai/DeepSeek-R1-MXFP4",
        "hf_revision": "abcdef0123456789abcdef0123456789abcdef01",
        "silicon": SiliconGen.TRN2,
        "lnc_config": 2,
        "tp_degree": 8,
        "pp_degree": 5,
        "stage_id": 0,
        "quant_format": QuantFormat.MXFP4,
        "runtime_engine": "nxdi_custom",
        "interstage_transport": PPTransportKind.POSIX_SHM_STAGE_WORKERS,
        "mailbox_tiers": ["32MB", "1MB", "8MB"],
        "allocator_mode": AllocatorMode.COLORING,
        "compiler_flags": ["--optlevel=2", "--logfile=/tmp/a.log", "--verbose"],
    }
    base.update(overrides)
    return NeffCacheDescriptor.model_validate(base)


def test_rfc8785_jcs_canonicalization_edge_cases() -> None:
    """Verify RFC 8785 JCS sorting, number normalization, escaping, and NaN rejection."""
    assert canonicalize_jcs({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert canonicalize_jcs({"z": -0.0, "y": 1.0, "x": True, "w": None}) == (
        '{"w":null,"x":true,"y":1,"z":0}'
    )
    assert canonicalize_jcs({"s": 'a"b\\c\n\t\x01'}) == '{"s":"a\\"b\\\\c\\n\\t\\u0001"}'
    with pytest.raises(ValueError, match="non-finite"):
        canonicalize_jcs({"bad": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        canonicalize_jcs({"bad": float("inf")})


def test_neff_cache_key_determinism_flag_stripping_and_collision_resistance() -> None:
    """Verify non-semantic flags & tier ordering are normalized while semantic changes alter SHA-256."""
    d1 = _sample_descriptor(
        mailbox_tiers=["32MB", "1MB", "8MB"],
        compiler_flags=["--optlevel=2", "--logfile", "/tmp/run1.log", "--output-dir=/tmp/out1", "-v"],
    )
    d2 = _sample_descriptor(
        mailbox_tiers=["1MB", "8MB", "32MB"],
        compiler_flags=["--optlevel=2", "--logfile=/var/tmp/run2.log", "--cache-dir", "/tmp/c2"],
    )
    k1 = build_neff_cache_key(d1)
    k2 = build_neff_cache_key(d2)
    assert len(k1) == 64
    assert k1 == k2
    assert strip_non_semantic_compiler_flags(d1.compiler_flags) == ["--optlevel=2"]

    # Every semantic axis must yield a distinct SHA-256 cache key
    variants = [
        _sample_descriptor(allocator_mode=AllocatorMode.LINEAR),
        _sample_descriptor(interstage_transport=PPTransportKind.NKI_COMM_STATIC_MAILBOX),
        _sample_descriptor(mailbox_tiers=["1MB", "8MB"]),
        _sample_descriptor(quant_format=QuantFormat.BF16),
        _sample_descriptor(stage_id=1),
        _sample_descriptor(compiler_flags=["--optlevel=3"]),
    ]
    keys = {k1, *(build_neff_cache_key(v) for v in variants)}
    assert len(keys) == 1 + len(variants)


def test_neff_cache_hydrator_atomic_publish_hit_and_corruption_rejection(tmp_path: Path) -> None:
    """Verify publish (If-None-Match + SHA256), remote hydrate, CAS hit, and corruption rejection."""
    src_dir = tmp_path / "compiled"
    src_dir.mkdir()
    neff_file = src_dir / "stage0.neff"
    meta_file = src_dir / "graph_meta.json"
    neff_file.write_bytes(b"NKI_NEFF_BINARY_PAYLOAD_" * 1024)
    meta_file.write_bytes(b'{"stage":0,"pa_block_size":32}')

    store = InMemoryObjectStore()
    cas_dir = tmp_path / "cas_local"
    hydrator = NeffCacheHydrator(local_cache_dir=cas_dir, backend=store, verify_sha256=True)
    desc = _sample_descriptor()

    # Initial hydrate is a clean miss
    miss = hydrator.hydrate(desc)
    assert miss.cache_hit is False
    assert miss.source == "miss"

    # First publish uploads all artifacts + manifest with If-None-Match: * and SHA256
    manifest, created_first = hydrator.publish(
        desc, {"stage0.neff": neff_file, "graph_meta.json": meta_file}
    )
    assert all(created_first.values())
    assert all(
        h["ChecksumAlgorithm"] == "SHA256" and h["IfNoneMatch"] == "*"
        for h in store.put_headers_log
    )

    # Second publish is idempotent under If-None-Match: *
    _, created_second = hydrator.publish(
        desc, {"stage0.neff": neff_file, "graph_meta.json": meta_file}
    )
    assert not any(created_second.values())

    # Remote hydration succeeds atomically and commits to local CAS
    res_remote = hydrator.hydrate(desc)
    assert res_remote.cache_hit is True
    assert res_remote.source == "remote_s3"
    assert res_remote.local_dir is not None
    assert (res_remote.local_dir / "stage0.neff").read_bytes() == neff_file.read_bytes()

    # Subsequent hydration hits local CAS with zero remote bytes transferred
    res_local = hydrator.hydrate(desc)
    assert res_local.cache_hit is True
    assert res_local.source == "local_cas"
    assert res_local.bytes_transferred == 0

    # Tampered remote payload MUST be rejected without committing corrupted files to CAS
    store.corrupt_object_for_test(
        f"neff-cas/v1/{manifest.cache_key}/stage0.neff",
        b"CORRUPTED_BYTES_" + b"X" * (neff_file.stat().st_size - 16),
    )
    cas_dir_2 = tmp_path / "cas_clean_node"
    hydrator_2 = NeffCacheHydrator(local_cache_dir=cas_dir_2, backend=store, verify_sha256=True)
    with pytest.raises(CacheIntegrityError, match="Corrupted remote artifact"):
        hydrator_2.hydrate(desc)
    assert not (cas_dir_2 / manifest.cache_key).exists()

    # Also verify LocalFsObjectStore O_EXCL If-None-Match semantics
    fs_store = LocalFsObjectStore(tmp_path / "fs_s3_mirror")
    fs_hydrator = NeffCacheHydrator(local_cache_dir=tmp_path / "cas_fs", backend=fs_store)
    _, fs_first = fs_hydrator.publish(desc, {"stage0.neff": neff_file})
    _, fs_second = fs_hydrator.publish(desc, {"stage0.neff": neff_file})
    assert fs_first["stage0.neff"] is True
    assert fs_second["stage0.neff"] is False
    fs_hit = fs_hydrator.hydrate(desc)
    assert fs_hit.cache_hit is True and fs_hit.source == "remote_s3"


@pytest.mark.parametrize("num_microbatches", [5, 8, 16])
def test_five_stage_multiprocess_posix_shm_pipeline(num_microbatches: int) -> None:
    """REAL 5-stage multi-process POSIX SHM pipeline test (M=5, 8, 16) with 0 leaked SHM segments."""
    rng = np.random.default_rng(100 + num_microbatches)
    inputs = [
        rng.normal(0.0, 1.0, size=(16, 64)).astype(np.float32) + np.float32(mb_id * 0.1)
        for mb_id in range(num_microbatches)
    ]
    valid_tokens = [8 + (mb_id % 8) for mb_id in range(num_microbatches)]

    pipeline = MultiStageShmPipeline(
        pp_degree=5,
        ring_capacity=8,  # Smaller than M=16 to exercise backpressure & ring wraparound!
        slot_bytes=16 * 64 * 4,
        worker_timeout_s=20.0,
    )
    result = pipeline.run_microbatches(inputs, valid_tokens_list=valid_tokens)

    assert result.pp_degree == 5
    assert result.num_microbatches == num_microbatches
    assert len(result.outputs) == num_microbatches
    assert len(result.shm_segment_names) == 6  # ingress + 4 inter-stage + egress
    assert result.leaked_shm_segments == ()  # ZERO leaked POSIX SHM segments!

    # Verify exact FIFO ordering, valid_tokens metadata, final stage_src==4, and exact numerical output
    for idx, out in enumerate(result.outputs):
        assert out.microbatch_id == idx
        assert out.valid_tokens == valid_tokens[idx]
        assert out.final_stage_src == 4
        expected = reference_stage_pipeline(inputs[idx], pp_degree=5)
        np.testing.assert_allclose(out.tensor, expected, rtol=1e-6, atol=1e-6)


def test_host_ram_kv_offloader_prefix_hash_and_lru_eviction() -> None:
    """Verify chained pa_block_size=32 prefix hashing, Rule-0 stats, and strict LRU eviction."""
    prompt_a = list(range(1, 97))  # 3 full blocks of 32 tokens
    prompt_b = list(range(1, 65)) + list(range(1000, 1032))  # Shares first 2 blocks!
    hashes_a = compute_prefix_block_hashes(prompt_a, block_size=32)
    hashes_b = compute_prefix_block_hashes(prompt_b, block_size=32)
    assert len(hashes_a) == 3 and len(hashes_b) == 3
    assert hashes_a[0] == hashes_b[0]
    assert hashes_a[1] == hashes_b[1]
    assert hashes_a[2] != hashes_b[2]

    # Budget holds exactly 2 blocks (each block = 1024 float32 = 4096 bytes -> ceiling 8192 bytes)
    offloader = HostRamKvOffloader(max_bytes=8192)
    assert offloader.stats().hit_rate is None  # Rule 0: unmeasured before lookups

    blk0 = np.full((32, 32), 1.0, dtype=np.float32)
    blk1 = np.full((32, 32), 2.0, dtype=np.float32)
    blk2 = np.full((32, 32), 3.0, dtype=np.float32)

    k0 = KvBlockKey("model-a", 0, hashes_a[0])
    k1 = KvBlockKey("model-a", 0, hashes_a[1])
    k2 = KvBlockKey("model-a", 0, hashes_a[2])

    assert offloader.put_block(k0, blk0) is True
    assert offloader.put_block(k1, blk1) is True
    # Touch k0 so k1 becomes LRU
    got0 = offloader.get_block(k0)
    assert got0 is not None and np.array_equal(got0, blk0)

    # Inserting k2 must evict k1 (LRU), preserving k0 (MRU)
    assert offloader.put_block(k2, blk2) is True
    assert offloader.contains(k0) is True
    assert offloader.contains(k1) is False
    assert offloader.contains(k2) is True

    assert offloader.get_block(k1) is None  # miss
    stats = offloader.stats()
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.evictions == 1
    assert stats.bytes_used == 8192
    assert stats.hit_rate == pytest.approx(0.5)


def test_expert_tiering_ewma_frequency_and_hysteresis() -> None:
    """Verify EWMA router frequency tracking and hysteresis-guarded HBM3e <-> DDR5 expert swaps."""
    mgr = ExpertTieringManager(
        num_layers=2,
        num_experts=8,
        hbm_slots_per_layer=4,
        expert_size_bytes=64 * 1024 * 1024,
        ewma_alpha=0.25,
        promote_margin=1.15,
        max_swaps_per_step=2,
    )
    # Initial hot set is {0, 1, 2, 3}; route heavily to cold experts {6, 7} and hot {0, 1}
    for _ in range(10):
        mgr.record_routing(0, [0, 1, 6, 7, 6, 7])

    plan = mgr.plan_tier_transitions(0)
    assert set(plan.prefetch_to_hbm) == {6, 7}
    assert set(plan.evict_to_ddr5) == {2, 3}
    assert plan.estimated_pcie_transfer_bytes == 2 * 64 * 1024 * 1024
    mgr.apply_plan(plan)

    snap = mgr.get_layer_snapshot(0)
    assert set(snap.hot_experts) == {0, 1, 6, 7}
    assert snap.ewma_frequencies[6] > snap.ewma_frequencies[2]
    assert snap.hbm_hit_rate is not None and 0.0 < snap.hbm_hit_rate < 1.0


def test_nxdi_worker_config_and_slice_launcher_env() -> None:
    """Verify NxDI NeuronConfig (pa_block_size=32, FP8 KV, prefix caching) and zero vLLM refs."""
    model = ModelMetadata(
        model_id="deepseek-ai/DeepSeek-R1-MXFP4",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.MXFP4,
        num_hidden_layers=60,
        hidden_size=7168,
        num_attention_heads=128,
        num_key_value_heads=16,
        head_dim=128,
        kv_cache_dtype="fp8_e4m3",
    )
    stages = [
        StagePlacement(
            stage_id=s,
            chips=[ChipCoord(row=s // 2, col=(s % 2) * 2), ChipCoord(row=s // 2, col=(s % 2) * 2 + 1)],
            lnc_ids=list(range(s * 8, (s + 1) * 8)),
            visible_cores_env=f"{s * 8}-{(s + 1) * 8 - 1}",
            tp_replica_group=list(range(s * 8, (s + 1) * 8)),
            layer_start=s * 12,
            layer_end=(s + 1) * 12,
            has_embed=(s == 0),
            has_lm_head=(s == 4),
            weights_gib_per_lnc=11.0,
            kv_headroom_gib_per_lnc=11.0,
        )
        for s in range(5)
    ]
    slice_alloc = SliceAllocation(
        slice_id="slice-flagship",
        pool_id="pool-a",
        pool_role=PoolRole.FLAGSHIP_REASONING,
        model_id=model.model_id,
        silicon=SiliconGen.TRN2,
        lnc_config=2,
        tp_degree=8,
        pp_degree=5,
        pp_transport=PPTransportKind.POSIX_SHM_STAGE_WORKERS,
        min_microbatches=5,
        visible_cores_env="0-39",
        lnc_share_ratio=40.0 / 64.0,
        total_hbm_gib=960.0,
        stages=stages,
    )

    cfg = build_nxdi_neuron_config(model, slice_alloc, max_batch_size=16, max_context_length=32768)
    kwargs = cfg.to_nxdi_kwargs()
    assert cfg.runtime_engine == "nxdi_custom"
    assert kwargs["is_block_kv_layout"] is True
    assert kwargs["pa_block_size"] == 32
    assert kwargs["pa_num_blocks"] >= 16
    assert kwargs["is_prefix_caching"] is True
    assert kwargs["attn_block_tkg_nki_kernel_enabled"] is True
    assert kwargs["enable_bucketing"] is True
    assert kwargs["kv_cache_dtype"] == "float8_e4m3fn"
    assert 32768 in kwargs["context_encoding_buckets"]
    assert 32768 in kwargs["token_generation_buckets"]
    assert "vllm" not in cfg.model_dump_json().lower()

    launch = build_slice_launch_plan(
        slice_alloc,
        compile_cache_url="s3://nki-box-neff-cache/prod/v1",
        shm_dir="/dev/shm/nki-box",
    )
    assert len(launch.stages) == 5
    assert launch.stages[0].env["NEURON_RT_VISIBLE_CORES"] == "0-7"
    assert launch.stages[4].env["NEURON_RT_VISIBLE_CORES"] == "32-39"
    assert launch.stages[0].env["NEURON_LOGICAL_NC_CONFIG"] == "2"
    assert launch.stages[0].env["NEURON_COMPILE_CACHE_URL"] == "s3://nki-box-neff-cache/prod/v1"


def test_ergo_vn_training_mesh_and_young_daly_math() -> None:
    """Verify 2x trn2.48xlarge (128 LNC / 3.2 Tbps EFAv3) QLoRA & Full BF16 FSDP + Young-Daly."""
    qlora = build_ergo_training_config(
        ErgoTrainingMode.QLORA_MXFP4, model_params_billions=32.0, tp_degree=8, pp_degree=1
    )
    fsdp = build_ergo_training_config(
        ErgoTrainingMode.FULL_BF16_FSDP, model_params_billions=32.0, tp_degree=8, pp_degree=1
    )

    for cfg in (qlora, fsdp):
        assert cfg.num_nodes == 2
        assert cfg.total_chips == 32
        assert cfg.total_lncs == 128
        assert cfg.total_hbm_gib == 3072.0
        assert cfg.efa_gbps_per_node == 3200
        assert cfg.tp_degree * cfg.pp_degree * cfg.dp_fsdp_degree == 128
        assert cfg.hbm_per_lnc.fits_hbm is True
        assert cfg.distributed_env["FI_PROVIDER"] == "efa"
        assert cfg.distributed_env["FI_EFA_USE_DEVICE_RDMA"] == "1"

    assert qlora.hbm_per_lnc.total_gib < fsdp.hbm_per_lnc.total_gib
    assert qlora.lora_rank == 64 and fsdp.lora_rank is None

    # Exact Young-Daly math check: delta=60s, MTBF=86400s (24h)
    yd = compute_young_daly_interval(checkpoint_time_sec=60.0, mtbf_sec=86400.0, step_time_sec=2.0)
    expected_young = math.sqrt(2.0 * 60.0 * 86400.0)
    assert yd.tau_young_sec == pytest.approx(expected_young, rel=1e-12)
    assert 0.9 * expected_young < yd.tau_daly_sec < expected_young
    assert yd.optimal_interval_steps == round(yd.tau_daly_sec / 2.0)
    assert 0.90 < yd.expected_efficiency < 1.0


def test_host_conditional_table_offloader_engram_and_ple() -> None:
    """Verify 0 GiB HBM3e Host DDR5 conditional embedding offload (DeepSeek Engram & Qwen4 PLE)."""
    from nki_box.runtime.host_kv_offload import ConditionalTableSpec, HostConditionalTableOffloader

    offloader = HostConditionalTableOffloader(max_ddr5_bytes=4 * 1024 * 1024)
    engram_spec = ConditionalTableSpec(
        table_name="deepseek_v41_engram",
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        num_rows=64,
        embedding_dim=16,
    )
    ple_spec = ConditionalTableSpec(
        table_name="qwen4_ple_ngram",
        model_id="Qwen/Qwen4-35B-A3B",
        num_rows=32,
        embedding_dim=8,
    )
    rng = np.random.default_rng(2026)
    engram_w = rng.standard_normal((64, 16)).astype(np.float32)
    ple_w = rng.standard_normal((32, 8)).astype(np.float32)
    offloader.register_table(engram_spec, engram_w)
    offloader.register_table(ple_spec, ple_w)

    out = offloader.lookup_tokens("deepseek_v41_engram", [0, 65, 128])
    assert out.shape == (3, 16)
    np.testing.assert_allclose(out[0], engram_w[0])
    np.testing.assert_allclose(out[1], engram_w[1])
    np.testing.assert_allclose(out[2], engram_w[0])
    summary = offloader.summary()
    assert summary["hbm_bytes_used"] == 0
    assert summary["ddr5_bytes_used"] == engram_w.nbytes + ple_w.nbytes
    assert summary["lookups"] == 1
    assert summary["rows_fetched"] == 3
