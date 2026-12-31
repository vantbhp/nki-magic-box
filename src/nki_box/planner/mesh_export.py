# SPDX-License-Identifier: Apache-2.0
"""Export NKI Magic Box StackConfig + PlacementPlan to MagicBoxMesh (`magic-box-mesh/v1` & `magic-box-node/v1`)."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from nki_box import __version__
from nki_box.contracts.archetype import QuantFormat
from nki_box.contracts.hardware import HardwareProfile, SiliconGen, load_hardware_profile
from nki_box.contracts.ir import PoolConfig, StackConfig
from nki_box.contracts.kernel import KernelPolicy
from nki_box.contracts.placement import PlacementPlan, PoolRole, SliceAllocation
from nki_box.planner.solver import solve_stack

CostTier = Literal["spot_burst", "economy", "workhorse", "flagship"]
SLATier = Literal["realtime", "standard", "batch"]

_SLUG_INVALID_RE = re.compile(r"[^a-z0-9._-]+")
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


@dataclass(frozen=True, slots=True)
class _MeshHardwareSpec:
    sku: str
    arch: str
    hbm_gib_per_device: float
    interconnect_kind: str
    collective_stack: str
    slice_kind: str
    native_fp8: bool
    native_mxfp4: bool
    native_mxfp8: bool


def _slugify(raw: str, *, max_len: int = 64, fallback: str = "node") -> str:
    cleaned = _SLUG_INVALID_RE.sub("-", raw.strip().lower()).strip("._-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}-{cleaned}" if cleaned else fallback
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    return cleaned or fallback


def _resolve_mesh_hardware(hw: HardwareProfile) -> _MeshHardwareSpec:
    inst = hw.instance_type.strip().lower()
    if inst == "trn1.2xlarge" or hw.silicon == SiliconGen.TRN1:
        return _MeshHardwareSpec(
            sku="trn1.2xlarge",
            arch="trn1_ncv2",
            hbm_gib_per_device=32.0,
            interconnect_kind="local_pcie",
            collective_stack="ncc_neuronlink",
            slice_kind="aws_trn2_lnc",
            native_fp8=False,
            native_mxfp4=False,
            native_mxfp8=False,
        )
    if inst == "trn3.48xlarge" or hw.silicon == SiliconGen.TRN3:
        return _MeshHardwareSpec(
            sku="trn3.48xlarge",
            arch="trn3_ncv4",
            hbm_gib_per_device=128.0,
            interconnect_kind="neuronlink_v4_torus_4x4",
            collective_stack="ncc_neuronlink",
            slice_kind="aws_trn2_lnc",
            native_fp8=True,
            native_mxfp4=True,
            native_mxfp8=True,
        )
    # Default: Trainium2 (trn2.48xlarge 4x4 torus or single-chip trn2.3xlarge)
    interconnect = "neuronlink_v3_torus_4x4" if hw.chips > 1 else "local_pcie"
    return _MeshHardwareSpec(
        sku="trn2.48xlarge",
        arch="trn2_ncv3",
        hbm_gib_per_device=96.0,
        interconnect_kind=interconnect,
        collective_stack="ncc_neuronlink",
        slice_kind="aws_trn2_lnc",
        native_fp8=True,
        native_mxfp4=False,
        native_mxfp8=False,
    )


def _map_quant_and_native(
    quant: QuantFormat,
    mesh_hw: _MeshHardwareSpec,
) -> tuple[str, bool]:
    if quant == QuantFormat.MXFP4:
        return "mxfp4", mesh_hw.native_mxfp4
    if quant == QuantFormat.MXFP8:
        return "mxfp8", mesh_hw.native_mxfp8
    if quant == QuantFormat.FP8_E4M3:
        return "fp8_e4m3", mesh_hw.native_fp8
    # BF16 and FP16 map cleanly to bf16 (native across trn1/trn2/trn3)
    return "bf16", True


def _map_sla_tier(role: PoolRole) -> SLATier:
    if role in (PoolRole.HIGH_THROUGHPUT_WORKHORSE, PoolRole.REPLICA_DP):
        return "realtime"
    if role == PoolRole.SHARED_ACCEL_SANDBOX:
        return "batch"
    return "standard"


def _infer_api_protocols(pool: PoolConfig) -> list[str]:
    caps = {c.strip().lower() for c in pool.capabilities}
    if "embeddings" in caps and not ({"chat", "reasoning", "coding", "tools", "fast"} & caps):
        return ["openai_embeddings"]
    protocols = ["openai_chat", "openai_completions", "anthropic_messages"]
    if "embeddings" in caps:
        protocols.append("openai_embeddings")
    return protocols


def _build_network_section(tailscale_ip: str) -> dict[str, Any]:
    addr = ipaddress.ip_address(tailscale_ip.strip())
    if addr.is_loopback:
        return {
            "mode": "loopback_mock",
            "listen_data_plane": "127.0.0.1:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": ["127.0.0.0/8"],
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
                "admin_api_key_env": "MAGIC_BOX_ADMIN_API_KEY",
            },
        }
    if isinstance(addr, ipaddress.IPv4Address) and addr in _TAILSCALE_CGNAT:
        return {
            "mode": "tailscale",
            "listen_data_plane": "100.64.0.10:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": ["100.64.0.0/10", "127.0.0.0/8"],
            "tailscale": {
                "tailnet_cidr": "100.64.0.0/10",
                "magic_dns_suffix": "magic-box.ts.net",
                "router_acl_tag": "tag:magic-box-mesh",
                "worker_acl_tag": "tag:magic-box-worker",
                "enforce_acl_tags": True,
                "use_tailscale_ssh": True,
            },
            "ssh": {
                "default_user": "ubuntu",
                "port": 22,
                "identity_file_env": "MAGIC_BOX_SSH_KEY",
                "strict_host_key": "accept-new",
            },
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
                "admin_api_key_env": "MAGIC_BOX_ADMIN_API_KEY",
            },
        }
    return {
        "mode": "lan_private",
        "listen_data_plane": "127.0.0.1:8080",
        "listen_admin": "127.0.0.1:9090",
        "require_private_bind": True,
        "allow_public_bind": False,
        "allowed_cidrs": ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8"],
        "auth": {
            "data_plane_bearer_env": "MESH_API_KEY",
            "admin_bearer_env": "MESH_ADMIN_TOKEN",
            "admin_api_key_env": "MAGIC_BOX_ADMIN_API_KEY",
        },
    }


def build_mesh_export_document(
    stack: StackConfig,
    *,
    hw: HardwareProfile | None = None,
    plan: PlacementPlan | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.30.1",
    cost_tier: CostTier = "spot_burst",
    base_port: int = 8000,
    stack_config_ref: str | None = None,
    fragment: bool = False,
) -> dict[str, Any]:
    """Build a schema-validated MagicBoxMesh YAML dictionary from a StackConfig + PlacementPlan."""
    # Validate tailscale_ip eagerly so malformed addresses fail cleanly.
    ipaddress.ip_address(tailscale_ip.strip())

    resolved_hw = hw if hw is not None else load_hardware_profile(stack.hardware.instance_type)
    resolved_plan = plan if plan is not None else solve_stack(stack, resolved_hw)
    mesh_hw = _resolve_mesh_hardware(resolved_hw)

    resolved_node_id = _slugify(
        node_id or f"aws-{resolved_hw.silicon.value}-{stack.metadata.name}",
        fallback="aws-trn2-01",
    )
    fabric_domain_id = _slugify(
        f"fabric-aws-{resolved_hw.silicon.value}-{resolved_node_id}",
        fallback="fabric-aws-trn2-01",
    )

    slices_by_pool: dict[str, list[SliceAllocation]] = {}
    for slc in resolved_plan.slices:
        slices_by_pool.setdefault(slc.pool_id, []).append(slc)

    partition_summary = (
        f"{resolved_hw.topology_kind.value}_lnc{stack.hardware.lnc_config}_"
        + "+".join(str(p.chips) for p in stack.pools)
    )
    hourly_usd: float | None = (
        stack.hardware.spot_price_override_usd_hr
        if (
            stack.hardware.spot_price_source == "override"
            and stack.hardware.spot_price_override_usd_hr is not None
            and stack.hardware.spot_price_override_usd_hr > 0.0
        )
        else None
    )

    fabric_domains: list[dict[str, Any]] = [
        {
            "domain_id": fabric_domain_id,
            "vendor": "aws_neuron",
            "interconnect_kind": mesh_hw.interconnect_kind,
            "collective_stack": mesh_hw.collective_stack,
            "scope": "intra_node",
            "node_ids": [resolved_node_id],
        }
    ]

    nodes: list[dict[str, Any]] = [
        {
            "node_id": resolved_node_id,
            "display_name": f"AWS EC2 {resolved_hw.instance_type} ({stack.metadata.name})",
            "provider": "aws_ec2",
            "region": stack.cache.region,
            "vendor": "aws_neuron",
            "sku": mesh_hw.sku,
            "arch": mesh_hw.arch,
            "device_count": resolved_hw.chips,
            "hbm_gib_per_device": mesh_hw.hbm_gib_per_device,
            "fabric_domain_id": fabric_domain_id,
            "tailscale_ip": tailscale_ip.strip(),
            "ssh_host": f"{resolved_node_id}.magic-box.ts.net",
            "hypervisor": {
                "kind": "nki-magic-box",
                "stack_config_ref": stack_config_ref or f"nki-magic-box/configs/stacks/{stack.metadata.preset.value}.yaml",
                "partition_summary": partition_summary,
            },
            "cost": {
                "cost_tier": cost_tier,
                "hourly_usd": hourly_usd,
                "pricing_source": "operator_override" if hourly_usd is not None else "unpriced",
            },
        }
    ]

    pools_out: list[dict[str, Any]] = []
    models_map: dict[str, dict[str, Any]] = {}
    next_port = base_port

    for pool_cfg in stack.pools:
        pool_slices = slices_by_pool.get(pool_cfg.pool_id, [])
        if not pool_slices:
            continue

        weight_dtype, require_native_quant = _map_quant_and_native(pool_cfg.quant_format, mesh_hw)
        use_patch = pool_cfg.kernel_policy != KernelPolicy.FALLBACK_ONLY
        patch_mode: Literal["surgical", "vanilla"] = "surgical" if use_patch else "vanilla"
        mesh_model_id = _slugify(pool_cfg.model_id, fallback="nki-model")
        mesh_pool_id = _slugify(f"pool-{resolved_node_id}-{pool_cfg.pool_id}", fallback="pool-nki")
        sla_tier = _map_sla_tier(pool_cfg.role)
        api_protocols = _infer_api_protocols(pool_cfg)
        pool_role_str = (
            "embedding" if api_protocols == ["openai_embeddings"] else pool_cfg.role.value
        )

        exported_slices: list[dict[str, Any]] = []
        for slc in pool_slices:
            slice_chips = len({coord.chip_id for st in slc.stages for coord in st.chips})
            slice_lncs = slice_chips * resolved_hw.lncs_per_chip
            slice_dp = (
                slc.dp_degree
                if (slc.tp_degree * slc.pp_degree * slc.dp_degree <= slice_lncs)
                else 1
            )
            exported_slices.append(
                {
                    "slice_id": _slugify(f"{resolved_node_id}-{slc.slice_id}", fallback="slice-nki"),
                    "node_id": resolved_node_id,
                    "hypervisor_ref_id": slc.pool_id,
                    "endpoint": f"http://{tailscale_ip.strip()}:{next_port}",
                    "health_path": "/readyz",
                    "metrics_path": "/metrics",
                    "telemetry_adapter": "nki_gateway_prometheus",
                    "hbm_budget_gib": round(float(slice_chips) * mesh_hw.hbm_gib_per_device, 2),
                    "max_context_tokens": pool_cfg.max_seq_len,
                    "use_patch": use_patch,
                    "parallelism": {
                        "tp": slc.tp_degree,
                        "pp": slc.pp_degree,
                        "ep": 1,
                        "dp": slice_dp,
                    },
                    "hardware_slice": {
                        "kind": mesh_hw.slice_kind,
                        "chips": slice_chips,
                        "lnc_config": slc.lnc_config,
                        "visible_lnc_cores": slc.visible_cores_env,
                        "interstage_transport": slc.pp_transport.value,
                    },
                }
            )
            next_port += 1

        pools_out.append(
            {
                "pool_id": mesh_pool_id,
                "display_name": (
                    f"{pool_cfg.model_id} ({mesh_hw.sku} {pool_cfg.pool_id}, {weight_dtype})"
                ),
                "model_id": mesh_model_id,
                "upstream_model_id": pool_cfg.model_id,
                "hf_repo": pool_cfg.hf_repo,
                "role": pool_role_str,
                "sla_tier": sla_tier,
                "vendor": "aws_neuron",
                "fabric_domain_id": fabric_domain_id,
                "weight_dtype": weight_dtype,
                "require_native_quant": require_native_quant,
                "engine": "nxdi_custom",
                "patch_mode": patch_mode,
                "patch_env_var": "NKI_KERNEL_POLICY",
                "cost_tier": cost_tier,
                "priority": 10,
                "slices": exported_slices,
            }
        )

        if mesh_model_id not in models_map:
            aliases: list[str] = []
            if pool_cfg.model_id != mesh_model_id:
                aliases.append(pool_cfg.model_id)
            if pool_cfg.hf_repo and pool_cfg.hf_repo not in aliases and pool_cfg.hf_repo != mesh_model_id:
                aliases.append(pool_cfg.hf_repo)
            models_map[mesh_model_id] = {
                "model_id": mesh_model_id,
                "display_name": f"{pool_cfg.model_id} (AWS Trainium {resolved_hw.silicon.value})",
                "aliases": aliases,
                "capabilities": list(pool_cfg.capabilities),
                "default_sla_tier": sla_tier,
                "pool_ids": [mesh_pool_id],
                "api_protocols": api_protocols,
            }
        else:
            existing_pools: list[str] = models_map[mesh_model_id]["pool_ids"]
            if mesh_pool_id not in existing_pools:
                existing_pools.append(mesh_pool_id)

    models_out = list(models_map.values())

    if fragment:
        return {
            "schema_version": "magic-box-node/v1",
            "fabric_domains": fabric_domains,
            "nodes": nodes,
            "pools": pools_out,
            "models": models_out,
        }

    mesh_env = "dev" if stack.metadata.environment == "development" else stack.metadata.environment
    mesh_name = _slugify(stack.metadata.name, fallback="nki-magic-box-mesh")

    return {
        "apiVersion": "magic-box-mesh/v1",
        "kind": "MeshConfig",
        "metadata": {
            "name": mesh_name,
            "cluster_id": _slugify(f"{mesh_name}-mesh", fallback="nki-mesh-01"),
            "environment": mesh_env,
            "preset": stack.metadata.preset.value,
            "owner": "nki-magic-box",
            "revision": f"v{__version__}-gate1",
            "labels": {
                "hypervisor": "nki-magic-box",
                "silicon": resolved_hw.silicon.value,
            },
        },
        "network": _build_network_section(tailscale_ip),
        "routing": {
            "algorithm": "composite_kv_queue_cost",
            "weights": {"w_cache": 0.35, "w_queue": 0.55, "w_cost": 0.10},
            "sla_tier_weight_overrides": {
                "realtime": {"w_cache": 0.40, "w_queue": 0.55, "w_cost": 0.05},
                "standard": {"w_cache": 0.35, "w_queue": 0.50, "w_cost": 0.15},
                "batch": {"w_cache": 0.15, "w_queue": 0.40, "w_cost": 0.45},
            },
            "normalization": {
                "prefix_block_bytes": 128,
                "prefix_max_blocks": 256,
                "prefix_min_blocks": 1,
                "prefix_cache_capacity": 65536,
                "prefix_cache_ttl_sec": 300,
                "max_queue_ref": 16,
                "kv_soft_cap": 0.80,
                "kv_hard_cap": 0.95,
                "epsilon_tie_band": 0.02,
                "cost_tier_scores": {
                    "spot_burst": 0.15,
                    "economy": 0.35,
                    "workhorse": 0.65,
                    "flagship": 1.00,
                },
            },
            "sticky_session_header": "X-MagicBox-Session-ID",
            "vendor_pin_header": "X-MagicBox-Vendor",
            "allow_cross_vendor_l7_fallback": True,
            "max_request_body_bytes": 16777216,
            "max_pre_first_byte_retries": 2,
            "upstream_connect_timeout_ms": 2000,
            "upstream_response_header_timeout_ms": 15000,
            "downstream_write_timeout_ms": 15000,
            "shutdown_drain_timeout_ms": 30000,
        },
        "telemetry": {
            "enabled": True,
            "scrape_interval_ms": 500,
            "scrape_timeout_ms": 300,
            "stale_after_ms": 1500,
            "concurrency_limit": 32,
            "max_scrape_body_bytes": 4194304,
        },
        "circuit_breaker": {
            "enabled": True,
            "ttft_timeout_ms": 15000,
            "max_tbt_stall_ms": 5000,
            "consecutive_stalls_to_trip": 2,
            "consecutive_5xx_to_trip": 3,
            "window_sec": 30,
            "min_window_samples": 5,
            "zombie_rate_threshold": 0.50,
            "open_cooldown_ms": 30000,
            "max_cooldown_ms": 120000,
            "half_open_max_probes": 1,
            "half_open_probe": {
                "enabled": True,
                "endpoint_path": "/v1/chat/completions",
                "prompt": "ping",
                "max_tokens": 4,
                "probe_timeout_ms": 5000,
                "success_threshold": 2,
            },
            "eject_scope": "slice",
            "no_healthy_backends_mode": "fail_closed",
        },
        "canary": {
            "enabled": False,
            "header_override": "X-MagicBox-Canary",
            "max_concurrent_shadow": 16,
            "experiments": [],
        },
        "fabric_domains": fabric_domains,
        "nodes": nodes,
        "pools": pools_out,
        "models": models_out,
    }


def render_mesh_export_yaml(
    stack: StackConfig,
    *,
    hw: HardwareProfile | None = None,
    plan: PlacementPlan | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.30.1",
    cost_tier: CostTier = "spot_burst",
    base_port: int = 8000,
    stack_config_ref: str | None = None,
    fragment: bool = False,
) -> str:
    """Serialize a stack into a deterministic Apache-2.0 annotated MagicBoxMesh YAML string."""
    doc = build_mesh_export_document(
        stack,
        hw=hw,
        plan=plan,
        node_id=node_id,
        tailscale_ip=tailscale_ip,
        cost_tier=cost_tier,
        base_port=base_port,
        stack_config_ref=stack_config_ref,
        fragment=fragment,
    )
    rendered = yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)
    return f"# SPDX-License-Identifier: Apache-2.0\n{rendered}"


def export_stack_yaml_to_mesh(
    stack_path: Path,
    *,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.30.1",
    cost_tier: CostTier = "spot_burst",
    base_port: int = 8000,
    fragment: bool = False,
) -> str:
    """Load a stack YAML from disk and emit its MagicBoxMesh YAML representation."""
    raw = yaml.safe_load(stack_path.read_text(encoding="utf-8"))
    stack = StackConfig.model_validate(raw)
    ref = f"nki-magic-box/{stack_path.as_posix()}" if not stack_path.is_absolute() else stack_path.name
    return render_mesh_export_yaml(
        stack,
        node_id=node_id,
        tailscale_ip=tailscale_ip,
        cost_tier=cost_tier,
        base_port=base_port,
        stack_config_ref=ref,
        fragment=fragment,
    )
