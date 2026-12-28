# SPDX-License-Identifier: Apache-2.0
"""Unit and Hypothesis property-based tests for the Adaptive Topology Planner."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nki_box.contracts.archetype import QuantFormat
from nki_box.contracts.hardware import ChipCoord, load_hardware_profile
from nki_box.contracts.ir import (
    HardwareStackSection,
    PoolConfig,
    RuntimeStackSection,
    StackConfig,
    StackMetadata,
)
from nki_box.contracts.placement import P2PLink, PoolRole, PPTransportKind, PresetKind
from nki_box.planner import (
    KNOWN_MODELS,
    PlacementVerificationError,
    coord_from_chip_id,
    direction_between,
    estimate_kv_bytes_per_token_per_lnc,
    estimate_max_kv_tokens,
    estimate_model_hbm_gib,
    estimate_pa_num_blocks,
    format_visible_cores,
    get_default_model_metadata,
    lnc_id_for,
    parse_visible_cores,
    partition_layers_dp,
    solve_preset,
    solve_stack,
    stage_layer_counts,
    torus_distance,
    verify_plan,
)

# --- Hypothesis Property-Based Tests (Deterministic via derandomize=True) ---


@settings(derandomize=True, max_examples=100)
@given(
    r1=st.integers(min_value=0, max_value=3),
    c1=st.integers(min_value=0, max_value=3),
    r2=st.integers(min_value=0, max_value=3),
    c2=st.integers(min_value=0, max_value=3),
    r3=st.integers(min_value=0, max_value=3),
    c3=st.integers(min_value=0, max_value=3),
)
def test_torus_distance_metric_axioms(
    r1: int, c1: int, r2: int, c2: int, r3: int, c3: int
) -> None:
    a = ChipCoord(row=r1, col=c1)
    b = ChipCoord(row=r2, col=c2)
    c = ChipCoord(row=r3, col=c3)

    d_ab = torus_distance(a, b)
    d_ba = torus_distance(b, a)
    d_bc = torus_distance(b, c)
    d_ac = torus_distance(a, c)

    assert 0 <= d_ab <= 4
    assert d_ab == d_ba
    assert (d_ab == 0) == (a == b)
    assert d_ac <= d_ab + d_bc

    if d_ab == 1:
        direction = direction_between(a, b)
        assert direction in {
            "north",
            "south",
            "east",
            "west",
            "wrap_west",
            "wrap_east",
            "wrap_north",
            "wrap_south",
        }


@settings(derandomize=True, max_examples=80)
@given(lnc_ids=st.lists(st.integers(min_value=0, max_value=63), min_size=1, max_size=64))
def test_visible_cores_round_trip(lnc_ids: list[int]) -> None:
    encoded = format_visible_cores(lnc_ids)
    decoded = parse_visible_cores(encoded)
    assert decoded == sorted(set(lnc_ids))


@settings(derandomize=True, max_examples=80)
@given(
    num_layers=st.integers(min_value=5, max_value=128),
    pp_degree=st.integers(min_value=1, max_value=8),
    embed_w=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    lm_head_w=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
)
def test_partition_layers_dp_properties(
    num_layers: int,
    pp_degree: int,
    embed_w: float,
    lm_head_w: float,
) -> None:
    if pp_degree > num_layers:
        return
    spans = partition_layers_dp(
        num_layers=num_layers,
        pp_degree=pp_degree,
        embed_weight_factor=embed_w,
        lm_head_weight_factor=lm_head_w,
    )
    assert len(spans) == pp_degree
    assert spans[0][0] == 0
    assert spans[-1][1] == num_layers

    counts = stage_layer_counts(spans)
    assert sum(counts) == num_layers
    assert all(c >= 1 for c in counts)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:], strict=False):
        assert e1 == s2
        assert s1 < e1 and s2 < e2

    # When lm_head overhead is strictly >= 1 layer and > embed overhead, final stage never exceeds max middle stage
    if pp_degree >= 3 and lm_head_w >= 1.25 and embed_w <= lm_head_w:
        assert counts[-1] <= max(counts[1:-1])


@settings(derandomize=True, max_examples=40)
@given(
    chip_partition=st.sampled_from(
        [
            [16],
            [8, 8],
            [8, 4, 4],
            [8, 4, 2, 2],
            [8, 4, 2, 1, 1],
            [8, 2, 1],
            [10, 4, 2],
            [10, 4],
            [12, 4],
            [6, 6, 4],
            [4, 4, 4, 4],
            [4, 2, 2, 1, 1],
            [2, 2, 2, 2, 2, 2, 2, 2],
            [1, 1, 1, 1],
        ]
    )
)
def test_flex_packing_proves_all_invariants_and_lnc_conservation(
    chip_partition: list[int],
) -> None:
    hw = load_hardware_profile("trn2_48xlarge")
    pools = [
        PoolConfig(
            pool_id=f"pool_{idx}",
            role=PoolRole.CUSTOM,
            model_id="Qwen4-35B-A3B",
            hf_repo="Qwen/Qwen4-35B-A3B",
            quant_format=QuantFormat.FP8_E4M3,
            chips=chips,
        )
        for idx, chips in enumerate(chip_partition)
    ]
    stack = StackConfig(
        metadata=StackMetadata(name="prop-flex", preset=PresetKind.FLEX_MULTI_FLAGSHIP),
        hardware=HardwareStackSection(instance_type="trn2.48xlarge"),
        runtime=RuntimeStackSection(interstage_transport=PPTransportKind.POSIX_SHM_STAGE_WORKERS),
        pools=pools,
    )
    plan = solve_stack(stack, hw=hw)
    verified = verify_plan(plan, hw)
    assert verified == {
        "I1_pow2_groups": True,
        "I2_torus_strides": True,
        "I3_disjoint": True,
        "I4_1hop_p2p": True,
        "HBM_fit": True,
    }
    assert plan.is_valid
    total_ratio = sum(s.lnc_share_ratio for s in plan.slices) + plan.unallocated_lnc_ratio
    assert abs(total_ratio - 1.0) <= 1e-6


# --- Exact Verified 4x4 Torus Map: CANONICAL_10_4_2 ---


def test_canonical_10_4_2_exact_snake_wrap_proof() -> None:
    hw = load_hardware_profile("trn2_48xlarge")
    plan = solve_preset(
        PresetKind.CANONICAL_10_4_2,
        hw=hw,
        transport=PPTransportKind.NKI_COMM_STATIC_MAILBOX,
        strict=True,
    )
    assert plan.is_valid
    assert plan.invariants_verified == {
        "I1_pow2_groups": True,
        "I2_torus_strides": True,
        "I3_disjoint": True,
        "I4_1hop_p2p": True,
        "HBM_fit": True,
    }
    assert len(plan.free_chips) == 0
    assert plan.unallocated_lnc_ratio == 0.0

    pool_a, pool_b, pool_c = plan.slices

    # Pool B (Row 0): chips [0, 1, 2, 3], "0-15", TP=16, 384 GiB
    assert [c.chip_id for c in pool_b.stages[0].chips] == [0, 1, 2, 3]
    assert pool_b.visible_cores_env == "0-15"
    assert pool_b.tp_degree == 16
    assert pool_b.pp_degree == 1
    assert pool_b.total_hbm_gib == 384.0

    # Pool C (Row 1 East): chips [6, 7], "24-31", TP=8, 192 GiB
    assert [c.chip_id for c in pool_c.stages[0].chips] == [6, 7]
    assert pool_c.visible_cores_env == "24-31"
    assert pool_c.tp_degree == 8
    assert pool_c.pp_degree == 1
    assert pool_c.total_hbm_gib == 192.0

    # Pool A (PP=5 x TP=8, 10 chips, 40 LNC, 960 GiB)
    assert pool_a.pp_degree == 5
    assert pool_a.tp_degree == 8
    assert pool_a.total_hbm_gib == 960.0
    assert pool_a.pp_transport == PPTransportKind.NKI_COMM_STATIC_MAILBOX
    assert pool_a.min_microbatches == 5

    s0, s1, s2, s3, s4 = pool_a.stages
    assert [c.chip_id for c in s0.chips] == [4, 5]
    assert s0.visible_cores_env == "16-23"
    assert s0.lnc_ids == list(range(16, 24))

    assert [c.chip_id for c in s1.chips] == [8, 9]
    assert s1.visible_cores_env == "32-39"
    assert s1.lnc_ids == list(range(32, 40))

    assert [c.chip_id for c in s2.chips] == [12, 13]
    assert s2.visible_cores_env == "48-55"
    assert s2.lnc_ids == list(range(48, 56))

    # S3 rank alignment: [c15=(3,3), c14=(3,2)] -> LNC rank order [60..63, 56..59], contiguous "56-63"
    assert [c.chip_id for c in s3.chips] == [15, 14]
    assert s3.visible_cores_env == "56-63"
    assert s3.lnc_ids == [60, 61, 62, 63, 56, 57, 58, 59]

    # S4 rank alignment: [c11=(2,3), c10=(2,2)] -> LNC rank order [44..47, 40..43], contiguous "40-47"
    assert [c.chip_id for c in s4.chips] == [11, 10]
    assert s4.visible_cores_env == "40-47"
    assert s4.lnc_ids == [44, 45, 46, 47, 40, 41, 42, 43]

    # Exact 1-hop P2P directions across all 4 transitions
    assert {lnk.direction for lnk in s0.outbound_p2p} == {"south"}
    assert {lnk.direction for lnk in s1.outbound_p2p} == {"south"}

    # Critical S2 -> S3 torus wrap proof: c12->c15 wrap_west d=1 AND c13->c14 east d=1
    s2_to_s3 = {(lnk.src_chip.chip_id, lnk.dst_chip.chip_id): lnk.direction for lnk in s2.outbound_p2p}
    assert s2_to_s3 == {(12, 15): "wrap_west", (13, 14): "east"}
    assert all(lnk.torus_hops == 1 for lnk in s2.outbound_p2p)
    assert torus_distance(coord_from_chip_id(12), coord_from_chip_id(15)) == 1
    assert torus_distance(coord_from_chip_id(13), coord_from_chip_id(14)) == 1

    # S3 -> S4 North
    s3_to_s4 = {(lnk.src_chip.chip_id, lnk.dst_chip.chip_id): lnk.direction for lnk in s3.outbound_p2p}
    assert s3_to_s4 == {(15, 11): "north", (14, 10): "north"}
    assert s4.outbound_p2p == []

    # Min-Max DP balances Stage 4 (has unquantized lm_head) so Stage 4 never OOMs
    assert s0.has_embed and not s0.has_lm_head
    assert s4.has_lm_head and not s4.has_embed
    assert (s4.layer_end - s4.layer_start) == 12
    assert all(stage.kv_headroom_gib_per_lnc > 5.0 for stage in pool_a.stages)


def test_canonical_10_4_2_pool_c_2x_tp4_mode() -> None:
    stack = StackConfig(
        metadata=StackMetadata(name="canon-2xtp4", preset=PresetKind.CANONICAL_10_4_2),
        hardware=HardwareStackSection(instance_type="trn2.48xlarge"),
        pools=[
            PoolConfig(
                pool_id="flagship",
                role=PoolRole.FLAGSHIP_REASONING,
                model_id="Amazon-FMR/Ergo",
                hf_repo="Amazon-FMR/Ergo",
                quant_format=QuantFormat.MXFP4,
                chips=10,
            ),
            PoolConfig(
                pool_id="workhorse",
                role=PoolRole.HIGH_THROUGHPUT_WORKHORSE,
                model_id="Workhorse-70B-FP8",
                hf_repo="meta-llama/Llama-3.3-70B-Instruct",
                quant_format=QuantFormat.FP8_E4M3,
                chips=4,
            ),
            PoolConfig(
                pool_id="sandbox",
                role=PoolRole.SHARED_ACCEL_SANDBOX,
                model_id="BGE-M3",
                hf_repo="BAAI/bge-m3",
                quant_format=QuantFormat.BF16,
                chips=2,
                tp=4,
                dp=2,
            ),
        ],
    )
    plan = solve_stack(stack, strict=True)
    assert plan.is_valid
    assert len(plan.slices) == 4
    sandbox_slices = [s for s in plan.slices if s.pool_id == "sandbox"]
    assert len(sandbox_slices) == 2
    assert [s.visible_cores_env for s in sandbox_slices] == ["24-27", "28-31"]
    assert all(s.tp_degree == 4 for s in sandbox_slices)


# --- All Presets & 16x1 Qwen4-35B-A3B Fit ---


@pytest.mark.parametrize(
    "preset",
    [
        PresetKind.CANONICAL_10_4_2,
        PresetKind.FLAGSHIP_TP64,
        PresetKind.MULTI_MODEL_8_4_4,
        PresetKind.HIGH_THROUGHPUT_16X1_DP,
        PresetKind.FLEX_MULTI_FLAGSHIP,
        PresetKind.DEV_SINGLE_CHIP_TRN1,
        PresetKind.DEV_SINGLE_CHIP_TRN2,
    ],
)
def test_all_presets_satisfy_all_five_invariants(preset: PresetKind) -> None:
    plan = solve_preset(preset, strict=True)
    assert plan.is_valid
    assert all(plan.invariants_verified.values())


def test_multi_model_8_4_4_exact_row_stripes() -> None:
    plan = solve_preset(PresetKind.MULTI_MODEL_8_4_4, strict=True)
    assert [s.visible_cores_env for s in plan.slices] == ["0-31", "32-47", "48-63"]
    assert [s.tp_degree for s in plan.slices] == [32, 16, 16]


def test_high_throughput_16x1_qwen4_35b_a3b_fit() -> None:
    hw = load_hardware_profile("trn2_48xlarge")
    qwen4 = get_default_model_metadata("Qwen4-35B-A3B", quant_format=QuantFormat.FP8_E4M3)
    plan = solve_preset(PresetKind.HIGH_THROUGHPUT_16X1_DP, hw=hw, models=[qwen4], strict=True)

    assert plan.is_valid
    assert len(plan.slices) == 16
    for idx, slc in enumerate(plan.slices):
        assert slc.tp_degree == 4
        assert slc.pp_degree == 1
        assert slc.total_hbm_gib == 96.0
        assert slc.visible_cores_env == f"{idx * 4}-{idx * 4 + 3}"
        stage = slc.stages[0]
        assert stage.kv_headroom_gib_per_lnc > 10.0
        pa_blocks = estimate_pa_num_blocks(
            stage.kv_headroom_gib_per_lnc,
            qwen4,
            tp_degree=4,
            stage_layers=qwen4.num_hidden_layers,
        )
        assert pa_blocks > 1000
        assert estimate_max_kv_tokens(
            stage.kv_headroom_gib_per_lnc,
            qwen4,
            tp_degree=4,
            stage_layers=qwen4.num_hidden_layers,
        ) == pa_blocks * 32


def test_dev_single_chip_presets_exact_cores() -> None:
    trn1_plan = solve_preset(PresetKind.DEV_SINGLE_CHIP_TRN1, strict=True)
    assert trn1_plan.slices[0].visible_cores_env == "0-1"
    assert trn1_plan.slices[0].tp_degree == 2
    assert trn1_plan.lnc_config == 1

    trn2_plan = solve_preset(PresetKind.DEV_SINGLE_CHIP_TRN2, strict=True)
    assert trn2_plan.slices[0].visible_cores_env == "0-3"
    assert trn2_plan.slices[0].tp_degree == 4
    assert trn2_plan.lnc_config == 2


def test_trn3_profile_supports_all_4x4_presets() -> None:
    hw_trn3 = load_hardware_profile("trn3_profile")
    plan = solve_preset(PresetKind.CANONICAL_10_4_2, hw=hw_trn3, strict=True)
    assert plan.is_valid
    assert plan.silicon.value == "trn3"
    assert plan.slices[0].total_hbm_gib == 1280.0


# --- Memory Model & Rejection of Ergo BF16 (2.22 TB) on Single trn2.48xlarge ---


def test_memory_model_flagship_hbm_and_kv_math() -> None:
    ergo_mxfp4 = KNOWN_MODELS["Amazon-FMR/Ergo"]
    ergo_bf16 = ergo_mxfp4.model_copy(update={"quant_format": QuantFormat.BF16})
    qwen4_fp8 = KNOWN_MODELS["Qwen4-35B-A3B"]
    qwen4_bf16 = qwen4_fp8.model_copy(update={"quant_format": QuantFormat.BF16})
    deepseek = KNOWN_MODELS["DeepSeek-V3"]
    glm = KNOWN_MODELS["GLM-MoE"]
    workhorse = KNOWN_MODELS["Workhorse-70B-FP8"]
    bge = KNOWN_MODELS["BGE-M3"]

    assert 575.0 <= estimate_model_hbm_gib(ergo_mxfp4) <= 590.0
    assert 2050.0 <= estimate_model_hbm_gib(ergo_bf16) <= 2085.0
    assert 31.0 <= estimate_model_hbm_gib(qwen4_fp8) <= 34.5
    assert 62.0 <= estimate_model_hbm_gib(qwen4_bf16) <= 67.0
    assert 615.0 <= estimate_model_hbm_gib(deepseek) <= 635.0
    assert 320.0 <= estimate_model_hbm_gib(glm) <= 340.0
    assert 65.0 <= estimate_model_hbm_gib(workhorse) <= 71.0
    assert 2.0 <= estimate_model_hbm_gib(bge) <= 2.4

    # FP8 KV cache (1B) uses ~half the bytes/token of BF16 KV cache (2B) with pa_block_size=32
    kv_fp8 = estimate_kv_bytes_per_token_per_lnc(ergo_mxfp4, tp_degree=8, stage_layers=13)
    kv_bf16 = estimate_kv_bytes_per_token_per_lnc(
        ergo_mxfp4.model_copy(update={"kv_cache_dtype": "bf16"}),
        tp_degree=8,
        stage_layers=13,
    )
    assert kv_fp8 < kv_bf16
    assert 1.9 <= (kv_bf16 / kv_fp8) <= 2.05


def test_reject_ergo_bf16_2_22tb_on_single_trn2_48xlarge() -> None:
    hw = load_hardware_profile("trn2_48xlarge")
    ergo_bf16 = get_default_model_metadata("Amazon-FMR/Ergo", quant_format=QuantFormat.BF16)

    # Confirm ~2.22 TB (~2068 GiB) exceeds 1,536 GiB single-node HBM3e
    ergo_bf16_gib = estimate_model_hbm_gib(ergo_bf16)
    assert ergo_bf16_gib > hw.total_hbm_gib

    plan_tp64 = solve_preset(PresetKind.FLAGSHIP_TP64, hw=hw, models=[ergo_bf16])
    assert not plan_tp64.is_valid
    assert plan_tp64.invariants_verified["HBM_fit"] is False
    assert plan_tp64.slices[0].stages[0].kv_headroom_gib_per_lnc < 0.0
    assert any("HBM_fit FAILED" in note for note in plan_tp64.notes)

    plan_snake = solve_preset(PresetKind.CANONICAL_10_4_2, hw=hw, models=[ergo_bf16])
    assert not plan_snake.is_valid
    assert plan_snake.invariants_verified["HBM_fit"] is False

    with pytest.raises(PlacementVerificationError) as exc_info:
        solve_preset(PresetKind.FLAGSHIP_TP64, hw=hw, models=[ergo_bf16], strict=True)
    assert "HBM_fit" in str(exc_info.value)


# --- Adversarial Invariant Violation Detection ---


def test_verify_plan_catches_each_invariant_violation() -> None:
    hw = load_hardware_profile("trn2_48xlarge")
    good_plan = solve_preset(PresetKind.CANONICAL_10_4_2, hw=hw, strict=True)

    # I1 violation: corrupt tp_replica_group length to non-power-of-2 (6)
    bad_i1 = good_plan.model_copy(deep=True)
    bad_i1.slices[0].stages[0].tp_replica_group = bad_i1.slices[0].stages[0].tp_replica_group[:6]
    assert verify_plan(bad_i1, hw)["I1_pow2_groups"] is False

    # I2 violation: chips c3=(0,3) and c4=(1,0) have contiguous LNCs 12-19 but torus_distance == 2!
    bad_i2 = good_plan.model_copy(deep=True)
    bad_i2.slices[2].stages[0].chips = [ChipCoord(row=0, col=3), ChipCoord(row=1, col=0)]
    bad_i2.slices[2].stages[0].lnc_ids = list(range(12, 20))
    bad_i2.slices[2].stages[0].tp_replica_group = list(range(12, 20))
    bad_i2.slices[2].stages[0].visible_cores_env = "12-19"
    assert verify_plan(bad_i2, hw)["I2_torus_strides"] is False

    # I3 violation: unallocated_lnc_ratio breaks conservation sum == 1.0
    bad_i3 = good_plan.model_copy(deep=True)
    bad_i3.unallocated_lnc_ratio = 0.25
    assert verify_plan(bad_i3, hw)["I3_disjoint"] is False

    # I4 violation: point a Pool A S0 P2P link onto Pool B chip c0=(0,0) (cross-slice & wrong dst)
    bad_i4 = good_plan.model_copy(deep=True)
    bad_i4.slices[0].stages[0].outbound_p2p[0] = P2PLink(
        src_lnc=lnc_id_for(4, 0),
        dst_lnc=lnc_id_for(0, 0),
        src_chip=ChipCoord(row=1, col=0),
        dst_chip=ChipCoord(row=0, col=0),
        torus_hops=1,
        direction="north",
    )
    assert verify_plan(bad_i4, hw)["I4_1hop_p2p"] is False

    # HBM_fit violation: set negative headroom on a stage
    bad_hbm = good_plan.model_copy(deep=True)
    bad_hbm.slices[1].stages[0].kv_headroom_gib_per_lnc = -0.5
    assert verify_plan(bad_hbm, hw)["HBM_fit"] is False


def test_canonical_10_4_2_strict_1hop_every_stage_and_contiguous_visible_cores() -> None:
    """Lock both mandatory CANONICAL_10_4_2 conditions:
    1. Every stage (2 adjacent chips = 8 LNCs) has 100% contiguous NEURON_RT_VISIBLE_CORES.
    2. Every transition Stage k -> Stage k+1 is a true 1-hop Torus link (no 2-hop jumps).
    """
    hw = load_hardware_profile("trn2_48xlarge")
    plan = solve_preset(
        PresetKind.CANONICAL_10_4_2,
        hw=hw,
        transport=PPTransportKind.POSIX_SHM_STAGE_WORKERS,
        strict=True,
    )

    # 1. Verify 100% contiguous NEURON_RT_VISIBLE_CORES on every stage across every slice
    for slc in plan.slices:
        for stage in slc.stages:
            assert "," not in stage.visible_cores_env, (
                f"Non-contiguous visible cores on {slc.slice_id} stage {stage.stage_id}: "
                f"{stage.visible_cores_env}"
            )
            parsed = parse_visible_cores(stage.visible_cores_env)
            assert parsed == sorted(stage.lnc_ids)
            assert parsed == list(range(parsed[0], parsed[-1] + 1))

    # 2. Verify every consecutive stage transition k -> k+1 in Pool A is strictly 1-hop
    pool_a = plan.slices[0]
    assert pool_a.pp_degree == 5
    assert pool_a.tp_degree == 8
    for stage_idx in range(pool_a.pp_degree - 1):
        src_stage = pool_a.stages[stage_idx]
        dst_stage = pool_a.stages[stage_idx + 1]
        assert len(src_stage.chips) == 2
        assert len(dst_stage.chips) == 2
        assert len(src_stage.outbound_p2p) == 8

        for lnk in src_stage.outbound_p2p:
            dist = torus_distance(lnk.src_chip, lnk.dst_chip, rows=4, cols=4)
            assert dist == 1, (
                f"Stage {stage_idx}->{stage_idx + 1} link {lnk.src_chip}->{lnk.dst_chip} "
                f"has torus_distance={dist}, expected 1"
            )
            assert lnk.torus_hops == 1

        # Verify rank-aligned chip-to-chip hop distance between paired chips is 1
        for src_chip, dst_chip in zip(src_stage.chips, dst_stage.chips, strict=True):
            assert torus_distance(src_chip, dst_chip, rows=4, cols=4) == 1

    # 3. Explicitly verify that a diagonal/non-adjacent 2-hop jump like (6,7) -> (8,9) is rejected
    # at BOTH the Pydantic contract layer (torus_hops <= 1) AND the verify_plan geometry check.
    from pydantic import ValidationError

    c6, c7 = coord_from_chip_id(6), coord_from_chip_id(7)
    c8, c9 = coord_from_chip_id(8), coord_from_chip_id(9)
    assert min(
        torus_distance(a, b, rows=4, cols=4) for a in (c6, c7) for b in (c8, c9)
    ) >= 2

    with pytest.raises(ValidationError):
        P2PLink(
            src_lnc=lnc_id_for(6, 0),
            dst_lnc=lnc_id_for(8, 0),
            src_chip=c6,
            dst_chip=c8,
            torus_hops=2,
            direction="south",
        )

    bad_jump_plan = plan.model_copy(deep=True)
    # Even if a caller spoofs torus_hops=1 on diagonal chips c8=(2,0) -> c13=(3,1) (true d=2),
    # verify_plan MUST reject I4_1hop_p2p.
    bad_jump_plan.slices[0].stages[1].outbound_p2p[0] = P2PLink(
        src_lnc=lnc_id_for(8, 0),
        dst_lnc=lnc_id_for(13, 0),
        src_chip=coord_from_chip_id(8),
        dst_chip=coord_from_chip_id(13),
        torus_hops=1,
        direction="south",
    )
    assert verify_plan(bad_jump_plan, hw)["I4_1hop_p2p"] is False
