# SPDX-License-Identifier: Apache-2.0
"""Prometheus FinOps/CFO metrics exporter with zero high-cardinality labels."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from nki_box.contracts.placement import PlacementPlan


class GatewayMetrics:
    """Isolated Prometheus metric registry enforcing bounded FinOps/CFO label cardinality.

    High-cardinality labels (such as ``request_id``, ``user_id``, or prompt text) are strictly
    forbidden on all metrics.
    """

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)

        self.spot_hourly_rate_usd = Gauge(
            "nki_spot_hourly_rate_usd",
            "Current AWS Spot hourly rate in USD (only set when measured or explicitly configured).",
            labelnames=("instance_type", "availability_zone"),
            registry=self.registry,
        )
        self.node_billed_seconds_total = Counter(
            "nki_node_billed_seconds_total",
            "Total wall-clock billed node seconds accumulated.",
            labelnames=("instance_type", "mode"),
            registry=self.registry,
        )
        self.node_compute_spend_usd_total = Counter(
            "nki_node_compute_spend_usd_total",
            "Accumulated node compute spend in USD attributed per pool.",
            labelnames=("instance_type", "pool_id"),
            registry=self.registry,
        )
        self.slice_lnc_allocated = Gauge(
            "nki_slice_lnc_allocated",
            "Logical NeuronCores (LNC) allocated to each topology slice.",
            labelnames=("slice_id", "pool_id", "model_id"),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "nki_tokens_total",
            "Total inference tokens processed (input or output).",
            labelnames=("pool_id", "model_id", "direction", "backend"),
            registry=self.registry,
        )
        self.overflow_spend_usd_total = Counter(
            "nki_overflow_spend_usd_total",
            "Accumulated external Overflow API spend in USD.",
            labelnames=("provider", "pool_id"),
            registry=self.registry,
        )
        self.host_onnx_latency_ms = Histogram(
            "nki_host_onnx_latency_ms",
            "Host CPU plugin execution latency in milliseconds (0 GiB HBM3e).",
            labelnames=("plugin",),
            buckets=(0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0),
            registry=self.registry,
        )

    def register_placement(self, plan: PlacementPlan) -> None:
        """Populate static LNC allocation gauges from a verified PlacementPlan."""
        for slc in plan.slices:
            lnc_count = sum(len(stage.lnc_ids) for stage in slc.stages)
            self.slice_lnc_allocated.labels(
                slice_id=slc.slice_id,
                pool_id=slc.pool_id,
                model_id=slc.model_id,
            ).set(float(lnc_count))

    def set_spot_hourly_rate(
        self,
        *,
        instance_type: str,
        availability_zone: str,
        hourly_rate_usd: float,
    ) -> None:
        self.spot_hourly_rate_usd.labels(
            instance_type=instance_type,
            availability_zone=availability_zone,
        ).set(hourly_rate_usd)

    def record_billed_seconds(self, *, instance_type: str, mode: str, seconds: float) -> None:
        if seconds > 0.0:
            self.node_billed_seconds_total.labels(
                instance_type=instance_type,
                mode=mode,
            ).inc(seconds)

    def record_compute_spend(self, *, instance_type: str, pool_id: str, usd: float) -> None:
        if usd > 0.0:
            self.node_compute_spend_usd_total.labels(
                instance_type=instance_type,
                pool_id=pool_id,
            ).inc(usd)

    def record_tokens(
        self,
        *,
        pool_id: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        backend: str,
    ) -> None:
        if input_tokens > 0:
            self.tokens_total.labels(
                pool_id=pool_id,
                model_id=model_id,
                direction="input",
                backend=backend,
            ).inc(input_tokens)
        if output_tokens > 0:
            self.tokens_total.labels(
                pool_id=pool_id,
                model_id=model_id,
                direction="output",
                backend=backend,
            ).inc(output_tokens)

    def record_overflow_spend(self, *, provider: str, pool_id: str, usd: float) -> None:
        if usd > 0.0:
            self.overflow_spend_usd_total.labels(
                provider=provider,
                pool_id=pool_id,
            ).inc(usd)

    def observe_host_plugin_latency(self, *, plugin: str, latency_ms: float) -> None:
        if latency_ms >= 0.0:
            self.host_onnx_latency_ms.labels(plugin=plugin).observe(latency_ms)

    def render_prometheus(self) -> tuple[bytes, str]:
        """Serialize registry to Prometheus text exposition format."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
