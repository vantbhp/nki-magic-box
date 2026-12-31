# SPDX-License-Identifier: Apache-2.0
"""Typer + Rich CLI for NKI Magic Box (`plan`, `export-mesh`, `up`, `launch`, `bench`, `cache`, `doctor`)."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import typer
import uvicorn
import yaml
from rich import box
from rich.console import Console
from rich.table import Table

from nki_box.agent.neuron_telemetry import detect_neuron_devices
from nki_box.contracts.archetype import ArchetypeKind, AttentionVariant, ModelMetadata
from nki_box.contracts.hardware import HardwareProfile, load_hardware_profile
from nki_box.contracts.ir import PoolConfig, StackConfig
from nki_box.contracts.kernel import KernelPolicy
from nki_box.contracts.placement import PlacementPlan, PPTransportKind, PresetKind
from nki_box.gateway.app import (
    SIMULATION_LABEL,
    _fallback_build_plan_from_stack,
    create_gateway_app,
)
from nki_box.planner.mesh_export import CostTier, render_mesh_export_yaml

app = typer.Typer(
    name="nki-box",
    help="NKI Magic Box — Universal Adaptive Inference Engine & NKI Kernel Stack for AWS Trainium.",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Manage local & S3 NEFF / weight artifact cache.", no_args_is_help=True)
app.add_typer(cache_app, name="cache")

console = Console()


def _load_stack(stack_path: Path) -> StackConfig:
    if not stack_path.exists():
        console.print(f"[red]Stack YAML not found:[/red] {stack_path}")
        raise typer.Exit(code=2)
    raw = yaml.safe_load(stack_path.read_text(encoding="utf-8"))
    return StackConfig.model_validate(raw)


def resolve_kernel_policy_override(cli_policy: KernelPolicy | None) -> KernelPolicy | None:
    """Resolve effective kernel policy from explicit CLI flag, `NKI_KERNEL_POLICY`, or `NKI_BOX_USE_PATCH`."""
    if cli_policy is not None:
        return cli_policy

    raw_policy = os.environ.get("NKI_KERNEL_POLICY", "").strip().lower()
    if raw_policy:
        try:
            return KernelPolicy(raw_policy)
        except ValueError as exc:
            valid = ", ".join(p.value for p in KernelPolicy)
            raise ValueError(
                f"Invalid NKI_KERNEL_POLICY={raw_policy!r} (expected one of: {valid})"
            ) from exc

    raw_patch = os.environ.get("NKI_BOX_USE_PATCH", "").strip().lower()
    if raw_patch:
        if raw_patch in ("0", "false", "off", "no"):
            return KernelPolicy.FALLBACK_ONLY
        if raw_patch in ("1", "true", "on", "yes"):
            return KernelPolicy.NKI_FIRST
        raise ValueError(
            f"Invalid NKI_BOX_USE_PATCH={raw_patch!r} (expected 0 or 1)"
        )

    return None


def _apply_kernel_policy(stack: StackConfig, policy: KernelPolicy | None) -> StackConfig:
    if policy is None:
        return stack
    updated_pools = [p.model_copy(update={"kernel_policy": policy}) for p in stack.pools]
    return stack.model_copy(update={"pools": updated_pools})


def _validate_pool_filter(stack: StackConfig, pool_id: str | None) -> None:
    if pool_id is None:
        return
    valid_ids = [p.pool_id for p in stack.pools]
    if pool_id not in valid_ids:
        console.print(
            f"[red]Unknown --pool '{pool_id}'.[/red] Available pools in stack: {', '.join(valid_ids)}"
        )
        raise typer.Exit(code=2)


def _check_nki_sdk_available() -> bool:
    try:
        from nki_box.kernels.dispatch import is_nki_sdk_available

        return bool(is_nki_sdk_available())
    except Exception:  # noqa: BLE001
        return importlib.util.find_spec("nki") is not None


def _pool_to_model_metadata(pool: PoolConfig) -> ModelMetadata:
    is_moe = (pool.num_routed_experts or 0) > 0
    is_mla = "deepseek" in pool.hf_repo.lower() or "deepseek" in pool.model_id.lower()
    return ModelMetadata(
        model_id=pool.model_id,
        archetype=ArchetypeKind.SPARSE_MOE if is_moe else ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.MLA if is_mla else AttentionVariant.GQA,
        quant_format=pool.quant_format,
        num_hidden_layers=pool.num_hidden_layers or 32,
        hidden_size=pool.hidden_size or 4096,
        num_attention_heads=pool.num_attention_heads or 32,
        num_key_value_heads=pool.num_key_value_heads or 8,
        num_routed_experts=pool.num_routed_experts or 0,
        num_shared_experts=pool.num_shared_experts or 0,
        max_position_embeddings=pool.max_seq_len,
        weights_gib_override=pool.weights_gib_override,
    )


def _call_solve_stack(
    stack: StackConfig,
    profile: HardwareProfile,
    *,
    strict: bool = False,
) -> PlacementPlan:
    try:
        from nki_box.planner.solver import solve_stack

        return solve_stack(stack, profile, strict=strict)
    except ImportError:
        return _fallback_build_plan_from_stack(stack, profile)


def _call_solve_preset(preset: PresetKind, profile: HardwareProfile) -> PlacementPlan | None:
    try:
        from nki_box.planner.solver import solve_preset

        return solve_preset(preset, profile)
    except Exception:  # noqa: BLE001
        return None


def _call_audit_model_kernels(stack: StackConfig, profile: HardwareProfile) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    try:
        from nki_box.archetypes.fallback_router import audit_model_kernels
    except ImportError:
        return reports

    for pool in stack.pools:
        try:
            meta = _pool_to_model_metadata(pool)
            report = audit_model_kernels(
                meta,
                profile,
                policy=pool.kernel_policy,
                enable_ssm_experimental=stack.runtime.enable_ssm_experimental,
            )
            reports.append(report.model_dump(mode="json"))
        except Exception:  # noqa: BLE001
            continue
    return reports


def _call_build_neff_cache_key(stack: StackConfig, pool_id: str) -> str:
    pool = next((p for p in stack.pools if p.pool_id == pool_id), stack.pools[0])
    profile = load_hardware_profile(stack.hardware.instance_type)
    try:
        from nki_box.cache.key_builder import NeffCacheDescriptor, build_neff_cache_key

        pp_deg = pool.pp or 1
        descriptor = NeffCacheDescriptor(
            model_id=pool.model_id,
            hf_revision=pool.revision,
            silicon=profile.silicon,
            lnc_config=stack.hardware.lnc_config,
            tp_degree=pool.tp or 1,
            pp_degree=pp_deg,
            quant_format=pool.quant_format,
            interstage_transport=(
                stack.runtime.interstage_transport if pp_deg > 1 else PPTransportKind.NONE
            ),
            mailbox_tiers=list(stack.runtime.nki_comm_mailboxes),
        )
        return build_neff_cache_key(descriptor)
    except Exception:  # noqa: BLE001
        pass

    material = (
        f"{pool.hf_repo}@{pool.revision}|{stack.hardware.instance_type}|"
        f"lnc={stack.hardware.lnc_config}|tp={pool.tp}|pp={pool.pp}|"
        f"quant={pool.quant_format.value}|seq={pool.max_seq_len}"
    )
    return f"neff-{hashlib.sha256(material.encode('utf-8')).hexdigest()[:24]}"


def _is_vllm_neuron_installed() -> bool:
    for pkg_name in ("vllm-neuron", "vllm_neuron"):
        try:
            importlib.metadata.version(pkg_name)
            return True
        except importlib.metadata.PackageNotFoundError:
            pass
    return importlib.util.find_spec("vllm_neuron") is not None


@app.command("plan")
def cmd_plan(
    stack_yaml: Path = typer.Argument(..., help="Path to MagicBoxStack YAML file."),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Override hardware profile name or path (e.g. trn2_48xlarge, trn3_profile).",
    ),
    target_instance: str | None = typer.Option(
        None,
        "--target-instance",
        help="Override target AWS instance type (e.g. trn2.48xlarge, trn1.2xlarge).",
    ),
    output_format: Literal["table", "json"] = typer.Option(
        "table",
        "--format",
        help="Output format: table or json.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Fail with exit code 2 if any placement invariant or strict kernel audit fails.",
    ),
) -> None:
    """Dry-run the Adaptive Topology Planner on CPU ($0 AWS cost). Exits 0 valid / 2 violation."""
    stack = _load_stack(stack_yaml)
    hw_key = profile or target_instance or stack.hardware.instance_type
    hw_profile = load_hardware_profile(hw_key)
    if target_instance is not None:
        stack = stack.model_copy(
            update={"hardware": stack.hardware.model_copy(update={"instance_type": target_instance})}
        )

    try:
        plan = _call_solve_stack(stack, hw_profile, strict=strict)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Placement violation:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    preset_hint = _call_solve_preset(stack.metadata.preset, hw_profile)
    kernel_audits = _call_audit_model_kernels(stack, hw_profile)

    strict_audit_violation = any(
        any(rec.get("strict_violation", False) for rec in rep.get("records", []))
        for rep in kernel_audits
    )
    has_violation = (not plan.is_valid) or (strict and strict_audit_violation)

    if output_format == "json":
        payload = {
            "plan": plan.model_dump(mode="json"),
            "is_valid": plan.is_valid,
            "strict_mode": strict,
            "preset_verified": preset_hint.is_valid if preset_hint is not None else None,
            "kernel_audits": kernel_audits,
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        table = Table(
            title=f"NKI Magic Box Plan: {stack.metadata.name} ({hw_profile.instance_type}, {hw_profile.silicon.value})",
            box=box.SIMPLE,
            title_justify="left",
        )
        table.add_column("Slice", style="cyan", no_wrap=True)
        table.add_column("Pool", no_wrap=True)
        table.add_column("Model", no_wrap=True)
        table.add_column("TP×PP×DP", no_wrap=True)
        table.add_column("Visible LNCs", no_wrap=True)
        table.add_column("Share", justify="right", no_wrap=True)
        table.add_column("HBM GiB", justify="right", no_wrap=True)
        table.add_column("Transport", no_wrap=True)

        for slc in plan.slices:
            table.add_row(
                slc.slice_id,
                slc.pool_id,
                slc.model_id,
                f"{slc.tp_degree}×{slc.pp_degree}×{slc.dp_degree}",
                slc.visible_cores_env,
                f"{slc.lnc_share_ratio * 100.0:.1f}%",
                f"{slc.total_hbm_gib:.1f}",
                slc.pp_transport.value,
            )
        plan_console = (
            console
            if console.width >= 124
            else Console(width=124, force_terminal=False)
        )
        plan_console.print(table)

        inv_table = Table(title="Placement Invariants", box=box.SIMPLE, title_justify="left")
        inv_table.add_column("Invariant", no_wrap=True)
        inv_table.add_column("Status", no_wrap=True)
        for name, passed in plan.invariants_verified.items():
            inv_table.add_row(name, "[green]PASS[/green]" if passed else "[red]FAIL[/red]")
        plan_console.print(inv_table)

    if has_violation:
        raise typer.Exit(code=2)


@app.command("export-mesh")
def cmd_export_mesh(
    stack_yaml: Path = typer.Argument(..., help="Path to MagicBoxStack YAML file."),
    node_id: str | None = typer.Option(
        None,
        "--node-id",
        help="Override exported MagicBoxMesh node_id slug.",
    ),
    tailscale_ip: str = typer.Option(
        "100.64.30.1",
        "--tailscale-ip",
        help="Tailscale/private IP address for exported slice endpoints.",
    ),
    cost_tier: CostTier = typer.Option(
        "spot_burst",
        "--cost-tier",
        help="Mesh cost tier (spot_burst, economy, workhorse, flagship).",
    ),
    base_port: int = typer.Option(
        8000,
        "--base-port",
        min=1024,
        max=65000,
        help="Starting TCP port assigned sequentially across exported slices (:8000, :8001, ...).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional output YAML path (prints to stdout when omitted).",
    ),
    fragment: bool = typer.Option(
        False,
        "--fragment",
        help="Emit a reusable magic-box-node/v1 node fragment instead of standalone magic-box-mesh/v1 MeshConfig.",
    ),
) -> None:
    """Export a MagicBoxStack YAML into a MagicBoxMesh (`magic-box-mesh/v1` or `magic-box-node/v1`) config."""
    stack = _load_stack(stack_yaml)
    hw_profile = load_hardware_profile(stack.hardware.instance_type)
    try:
        plan = _call_solve_stack(stack, hw_profile, strict=False)
        stack_ref = (
            f"nki-magic-box/{stack_yaml.as_posix()}"
            if not stack_yaml.is_absolute()
            else stack_yaml.name
        )
        rendered = render_mesh_export_yaml(
            stack,
            hw=hw_profile,
            plan=plan,
            node_id=node_id,
            tailscale_ip=tailscale_ip,
            cost_tier=cost_tier,
            base_port=base_port,
            stack_config_ref=stack_ref,
            fragment=fragment,
        )
    except ValueError as exc:
        console.print(f"[red]Mesh export error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Exported MagicBoxMesh YAML:[/green] {output}")
    else:
        typer.echo(rendered, nl=False)


@app.command("up")
def cmd_up(
    stack_yaml: Path = typer.Argument(..., help="Path to MagicBoxStack YAML file."),
    simulate: bool = typer.Option(
        False,
        "--simulate",
        help=(
            "Run interactive Gate-1 CPU Dry-Run ($0 AWS cost): serves OpenAI/Anthropic API "
            "(with SSE streaming) + live Web Dashboard on a single FastAPI port."
        ),
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", help="Bind TCP port."),
    pool: str | None = typer.Option(
        None,
        "--pool",
        help="Optional single pool_id to serve exclusively on this port (e.g. pool_a, pool_b, pool_c).",
    ),
    kernel_policy: KernelPolicy | None = typer.Option(
        None,
        "--kernel-policy",
        help="Override kernel dispatch policy for all pools (or set NKI_KERNEL_POLICY / NKI_BOX_USE_PATCH).",
    ),
) -> None:
    """Start the unified NKI Magic Box API Gateway + Web Dashboard (`--simulate` for $0 CPU dry-run)."""
    stack = _load_stack(stack_yaml)
    try:
        effective_policy = resolve_kernel_policy_override(kernel_policy)
    except ValueError as exc:
        console.print(f"[red]Kernel policy error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    stack = _apply_kernel_policy(stack, effective_policy)
    _validate_pool_filter(stack, pool)

    has_silicon = bool(detect_neuron_devices()) and _check_nki_sdk_available()
    if not simulate and not has_silicon:
        console.print(
            "[red]No physical /dev/neuron* Trainium silicon detected.[/red] "
            "Pass [bold]--simulate[/bold] to launch the interactive Gate-1 CPU Dry-Run "
            "($0 AWS cost, clearly labeled [SIMULATION / GATE-1 CPU DRY-RUN])."
        )
        raise typer.Exit(code=2)

    resolved_mode: Literal["silicon", "sim"] = "sim" if simulate else "silicon"
    try:
        gateway_app = create_gateway_app(stack, mode=resolved_mode, pool_filter=pool)
    except RuntimeError as exc:
        console.print(f"[red]Gateway startup refused:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    pool_label = f", pool={pool}" if pool else ""
    if resolved_mode == "sim":
        console.print(
            f"[yellow]{SIMULATION_LABEL}[/yellow] "
            f"Unified Gateway + Dashboard on http://{host}:{port}/ "
            f"(preset={stack.metadata.preset.value}{pool_label}, $0 AWS cost — silicon metrics unmeasured)"
        )
        console.print(
            f"  Dashboard:  http://{host}:{port}/\n"
            f"  Health:     http://{host}:{port}/health\n"
            f"  Metrics:    http://{host}:{port}/metrics\n"
            f"  OpenAI API: http://{host}:{port}/v1/chat/completions\n"
            f"  Anthropic:  http://{host}:{port}/v1/messages"
        )
    else:
        console.print(
            f"[green]NKI Magic Box Silicon Engine[/green] starting on http://{host}:{port}/ "
            f"(preset={stack.metadata.preset.value}{pool_label})"
        )
    uvicorn.run(gateway_app, host=host, port=port)


@app.command("launch")
def cmd_launch(
    stack_yaml: Path = typer.Argument(..., help="Path to MagicBoxStack YAML file."),
    mode: Literal["auto", "silicon", "sim"] = typer.Option(
        "auto",
        "--mode",
        help="Execution mode: auto (probe /dev/neuron*), silicon, or sim.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", help="Bind TCP port."),
    pool: str | None = typer.Option(
        None,
        "--pool",
        help="Optional single pool_id to serve exclusively on this port (e.g. pool_a, pool_b, pool_c).",
    ),
    kernel_policy: KernelPolicy | None = typer.Option(
        None,
        "--kernel-policy",
        help="Override kernel dispatch policy for all pools (or set NKI_KERNEL_POLICY / NKI_BOX_USE_PATCH).",
    ),
) -> None:
    """Launch the Dual-Protocol OpenAI + Anthropic Gateway for a stack.yaml."""
    stack = _load_stack(stack_yaml)
    try:
        effective_policy = resolve_kernel_policy_override(kernel_policy)
    except ValueError as exc:
        console.print(f"[red]Kernel policy error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    stack = _apply_kernel_policy(stack, effective_policy)
    _validate_pool_filter(stack, pool)

    resolved_mode: Literal["silicon", "sim"]
    if mode == "auto":
        has_hw = bool(detect_neuron_devices()) and _check_nki_sdk_available()
        resolved_mode = "silicon" if has_hw else "sim"
    else:
        resolved_mode = mode

    try:
        gateway_app = create_gateway_app(stack, mode=resolved_mode, pool_filter=pool)
    except RuntimeError as exc:
        console.print(f"[red]Gateway startup refused:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    pool_label = f", pool={pool}" if pool else ""
    console.print(
        f"[bold]NKI Magic Box Gateway[/bold] starting on http://{host}:{port} "
        f"(mode={resolved_mode}, preset={stack.metadata.preset.value}{pool_label})"
    )
    uvicorn.run(gateway_app, host=host, port=port)


@app.command("bench")
def cmd_bench(
    stack_yaml: Path = typer.Option(
        Path("configs/stacks/canonical_10_4_2.yaml"),
        "--stack",
        help="Path to MagicBoxStack YAML file.",
    ),
    allow_sim: bool = typer.Option(
        False,
        "--allow-sim",
        help="Explicitly allow CPU simulation benchmark (stamped SIMULATION_NOT_SILICON).",
    ),
    requests: int = typer.Option(4, "--requests", min=1, max=64, help="Number of requests to run."),
    output_format: Literal["table", "json"] = typer.Option(
        "table",
        "--format",
        help="Output format: table or json.",
    ),
) -> None:
    """Run local latency benchmark. Refuses cpu-sim unless --allow-sim is explicitly passed."""
    has_silicon = bool(detect_neuron_devices()) and _check_nki_sdk_available()
    if not has_silicon and not allow_sim:
        console.print(
            "[red]Refusing benchmark on cpu-sim without --allow-sim.[/red] "
            "No physical /dev/neuron* silicon detected. Pass --allow-sim to run a clearly "
            "stamped SIMULATION_NOT_SILICON harness check."
        )
        raise typer.Exit(code=2)

    stack = _load_stack(stack_yaml)
    resolved_mode: Literal["silicon", "sim"] = "silicon" if has_silicon else "sim"
    gateway_app = create_gateway_app(stack, mode=resolved_mode)

    async def _run_bench() -> list[float]:
        transport = httpx.ASGITransport(app=gateway_app)
        latencies: list[float] = []
        async with httpx.AsyncClient(transport=transport, base_url="http://nki-bench") as client:
            for idx in range(requests):
                t0 = time.perf_counter()
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": f"Benchmark probe #{idx}"}],
                        "max_tokens": 16,
                    },
                )
                resp.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000.0)
        return latencies

    latencies_ms = asyncio.run(_run_bench())
    sorted_lat = sorted(latencies_ms)
    p50_ms = sorted_lat[len(sorted_lat) // 2]
    p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))]
    stamp = "SILICON_MEASURED" if has_silicon else "SIMULATION_NOT_SILICON"

    result = {
        "benchmark_stamp": stamp,
        "mode": resolved_mode,
        "requests_completed": len(latencies_ms),
        "wall_clock_p50_ms": round(p50_ms, 3),
        "wall_clock_p95_ms": round(p95_ms, 3),
        "silicon_tok_s": None,
        "disclaimer": (
            "Measured on physical Neuron silicon."
            if has_silicon
            else "SIMULATION_NOT_SILICON: CPU wall-clock API overhead only; NOT Trainium2 silicon performance."
        ),
    }

    if output_format == "json":
        typer.echo(json.dumps(result, indent=2))
    else:
        table = Table(title=f"NKI Magic Box Benchmark [{stamp}]")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Stamp", f"[yellow]{stamp}[/yellow]" if not has_silicon else f"[green]{stamp}[/green]")
        table.add_row("Requests", str(len(latencies_ms)))
        table.add_row("Wall-Clock p50 (ms)", f"{p50_ms:.3f}")
        table.add_row("Wall-Clock p95 (ms)", f"{p95_ms:.3f}")
        table.add_row("Silicon tok/s", "N/A (not measured on silicon)")
        console.print(table)


@cache_app.command("status")
def cmd_cache_status(
    stack_yaml: Path | None = typer.Option(None, "--stack", help="Optional stack YAML."),
    cache_dir: Path = typer.Option(
        Path.home() / ".cache" / "nki-magic-box",
        "--cache-dir",
        help="Local NEFF cache directory.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Inspect local NEFF cache directory and deterministic cache keys."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    artifacts = sorted(p for p in cache_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in artifacts)

    keys: dict[str, str] = {}
    s3_uri: str | None = None
    if stack_yaml is not None and stack_yaml.exists():
        stack = _load_stack(stack_yaml)
        s3_uri = stack.cache.s3_uri
        for pool in stack.pools:
            keys[pool.pool_id] = _call_build_neff_cache_key(stack, pool.pool_id)

    payload = {
        "cache_dir": str(cache_dir),
        "artifact_count": len(artifacts),
        "total_bytes": total_bytes,
        "s3_uri": s3_uri,
        "computed_keys": keys,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
    else:
        table = Table(title="NKI Magic Box Cache Status")
        table.add_column("Field")
        table.add_column("Value")
        table.add_row("Local Cache Dir", str(cache_dir))
        table.add_row("Local Artifacts", str(len(artifacts)))
        table.add_row("Total Size (bytes)", str(total_bytes))
        table.add_row("Configured S3 URI", s3_uri or "none")
        for pool_id, key in keys.items():
            table.add_row(f"NEFF Key ({pool_id})", key)
        console.print(table)


@cache_app.command("pull")
def cmd_cache_pull(
    stack_yaml: Path = typer.Argument(..., help="Path to MagicBoxStack YAML file."),
    cache_dir: Path = typer.Option(
        Path.home() / ".cache" / "nki-magic-box",
        "--cache-dir",
        help="Local destination directory.",
    ),
) -> None:
    """Pull precompiled NEFF artifacts from configured S3 VPC Endpoint cache."""
    stack = _load_stack(stack_yaml)
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = {pool.pool_id: _call_build_neff_cache_key(stack, pool.pool_id) for pool in stack.pools}

    if importlib.util.find_spec("boto3") is None:
        console.print(
            "[yellow]boto3 is not installed[/yellow] (install optional extra `cloud` for S3 sync). "
            f"Computed keys for {stack.cache.s3_uri}: {json.dumps(keys)}"
        )
        raise typer.Exit(code=0)

    boto3 = importlib.import_module("boto3")
    s3_uri = stack.cache.s3_uri
    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    s3_client = boto3.client("s3", region_name=stack.cache.region)

    pulled = 0
    for pool_id, key in keys.items():
        remote_key = f"{prefix.rstrip('/')}/{key}.neff.zst" if prefix else f"{key}.neff.zst"
        dest = cache_dir / f"{key}.neff.zst"
        try:
            s3_client.download_file(bucket, remote_key, str(dest))
            pulled += 1
            console.print(f"[green]Pulled[/green] {pool_id} -> {dest}")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]Cache miss / S3 unavailable[/yellow] ({remote_key}): {exc}")

    console.print(f"Cache pull finished: {pulled}/{len(keys)} artifacts downloaded.")


@cache_app.command("push")
def cmd_cache_push(
    stack_yaml: Path = typer.Argument(..., help="Path to MagicBoxStack YAML file."),
    cache_dir: Path = typer.Option(
        Path.home() / ".cache" / "nki-magic-box",
        "--cache-dir",
        help="Local source cache directory.",
    ),
) -> None:
    """Push local NEFF artifacts with SHA-256 verification to configured S3 cache."""
    stack = _load_stack(stack_yaml)
    if not cache_dir.is_dir():
        console.print(f"[red]Local cache directory does not exist:[/red] {cache_dir}")
        raise typer.Exit(code=2)

    local_files = sorted(p for p in cache_dir.glob("*.neff*") if p.is_file())
    if not local_files:
        console.print(f"No local .neff artifacts found in {cache_dir}.")
        raise typer.Exit(code=0)

    if importlib.util.find_spec("boto3") is None:
        console.print(
            "[yellow]boto3 is not installed[/yellow] (install optional extra `cloud` to push to S3)."
        )
        raise typer.Exit(code=2)

    boto3 = importlib.import_module("boto3")
    s3_uri = stack.cache.s3_uri
    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    s3_client = boto3.client("s3", region_name=stack.cache.region)

    for artifact in local_files:
        sha256_hex = hashlib.sha256(artifact.read_bytes()).hexdigest()
        remote_key = f"{prefix.rstrip('/')}/{artifact.name}" if prefix else artifact.name
        s3_client.upload_file(
            str(artifact),
            bucket,
            remote_key,
            ExtraArgs={"Metadata": {"sha256": sha256_hex}},
        )
        console.print(f"[green]Pushed[/green] {artifact.name} (sha256={sha256_hex[:12]}...)")


@cache_app.command("prune")
def cmd_cache_prune(
    s3: bool = typer.Option(False, "--s3", help="Prune remote S3 cache objects (destructive)."),
    confirm: bool = typer.Option(
        False,
        "--confirm",
        help="Required explicit confirmation for destructive --s3 pruning.",
    ),
    cache_dir: Path = typer.Option(
        Path.home() / ".cache" / "nki-magic-box",
        "--cache-dir",
        help="Local cache directory to prune.",
    ),
    s3_uri: str | None = typer.Option(None, "--s3-uri", help="Target S3 URI when using --s3."),
    region: str = typer.Option("us-east-2", "--region", help="AWS region for S3 cache."),
) -> None:
    """Prune local cache or remote S3 cache (--s3 strictly requires --confirm)."""
    if s3 and not confirm:
        console.print(
            "[red]Refusing destructive remote S3 cache prune without --confirm.[/red] "
            "Re-run with `--s3 --confirm` to proceed."
        )
        raise typer.Exit(code=2)

    removed_local = 0
    if cache_dir.is_dir():
        for artifact in list(cache_dir.glob("*")):
            if artifact.is_file():
                artifact.unlink()
                removed_local += 1

    if s3:
        if not s3_uri:
            console.print("[red]--s3-uri is required when pruning remote S3 cache.[/red]")
            raise typer.Exit(code=2)
        if importlib.util.find_spec("boto3") is None:
            console.print("[red]boto3 is required for --s3 cache prune.[/red]")
            raise typer.Exit(code=2)
        boto3 = importlib.import_module("boto3")
        bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
        s3_client = boto3.client("s3", region_name=region)
        listed = s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        keys = [{"Key": obj["Key"]} for obj in listed.get("Contents", [])]
        if keys:
            s3_client.delete_objects(Bucket=bucket, Delete={"Objects": keys})
        console.print(f"Pruned {removed_local} local files and {len(keys)} S3 objects.")
        return

    console.print(f"Pruned {removed_local} local cache files from {cache_dir}.")


@app.command("doctor")
def cmd_doctor(
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON diagnostics."),
) -> None:
    """Inspect OS/arch, /dev/neuron*, LNC config, /dev/shm, NKI SDK, and zero vllm-neuron check."""
    neuron_devices = detect_neuron_devices()
    nki_sdk_ready = _check_nki_sdk_available()
    vllm_neuron_present = _is_vllm_neuron_installed()
    lnc_env = os.environ.get("NEURON_LOGICAL_NC_CONFIG")

    shm_path = Path("/dev/shm")
    shm_exists = shm_path.is_dir()
    shm_free_gib: float | None = None
    if shm_exists and hasattr(os, "statvfs"):
        try:
            st = os.statvfs(str(shm_path))
            shm_free_gib = round((st.f_bavail * st.f_frsize) / (1024.0**3), 2)
        except OSError:
            shm_free_gib = None

    report = {
        "os": platform.system(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "neuron_devices": neuron_devices,
        "neuron_device_count": len(neuron_devices),
        "lnc_config_env": lnc_env,
        "dev_shm_available": shm_exists,
        "dev_shm_free_gib": shm_free_gib,
        "nki_sdk_available": nki_sdk_ready,
        "vllm_neuron_installed": vllm_neuron_present,
        "clean_room_zero_vllm_neuron_ok": not vllm_neuron_present,
        "recommended_mode": "silicon" if (neuron_devices and nki_sdk_ready) else "sim",
    }

    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        table = Table(title="NKI Magic Box Doctor")
        table.add_column("Check")
        table.add_column("Value")
        table.add_column("Status")

        table.add_row("OS / Arch", f"{report['os']} / {report['arch']}", "[green]OK[/green]")
        table.add_row("Python", str(report["python_version"]), "[green]OK[/green]")
        table.add_row(
            "/dev/neuron*",
            f"{len(neuron_devices)} devices",
            "[green]SILICON[/green]" if neuron_devices else "[yellow]CPU-SIM[/yellow]",
        )
        table.add_row(
            "NEURON_LOGICAL_NC_CONFIG",
            str(lnc_env or "unset (default LNC=2 on trn2)"),
            "[green]OK[/green]",
        )
        table.add_row(
            "/dev/shm",
            f"available ({shm_free_gib} GiB free)" if shm_exists else "unavailable (macOS/non-Linux)",
            "[green]OK[/green]" if shm_exists else "[yellow]INFO[/yellow]",
        )
        table.add_row(
            "NKI SDK (`nki`)",
            "installed" if nki_sdk_ready else "not installed",
            "[green]OK[/green]" if nki_sdk_ready else "[yellow]CPU-SIM[/yellow]",
        )
        table.add_row(
            "Zero `vllm-neuron` Check",
            "absent (clean-room verified)" if not vllm_neuron_present else "DETECTED!",
            "[green]PASS[/green]" if not vllm_neuron_present else "[red]FAIL[/red]",
        )
        console.print(table)

    if vllm_neuron_present:
        raise typer.Exit(code=2)
