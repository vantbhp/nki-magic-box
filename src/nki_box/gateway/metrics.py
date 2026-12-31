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
    """Isolated Prometheus metric registry enforcing bounded FinOps/CFO & Mesh label cardinality.

    High-cardinality labels (such as ``request_id``, ``user_id``, or prompt text) are strictly
    forbidden on all metrics.
    """

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self._pool_slices: dict[str, list[tuple[str, str]]] = {}

        # MagicBoxMesh `nki_gateway_prometheus` contract gauges
        self.inflight_requests = Gauge(
            "nki_box_inflight_requests",
            "Current number of in-flight inference requests executing on this slice.",
            labelnames=("model_name", "pool_id", "slice_id"),
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "nki_box_queue_depth",
            "Current number of queued inference requests or pending prefill chunks on this slice.",
            labelnames=("model_name", "pool_id", "slice_id"),
            registry=self.registry,
        )
        self.kv_cache_utilization = Gauge(
            "nki_box_kv_cache_utilization",
            "Current KV cache utilization ratio in [0.0, 1.0] for this slice.",
            labelnames=("model_name", "pool_id", "slice_id"),
            registry=self.registry,
        )
        self.prefix_cache_hit_rate = Gauge(
            "nki_box_prefix_cache_hit_rate",
            "Rolling prefix cache hit rate ratio in [0.0, 1.0] for this slice.",
            labelnames=("model_name", "pool_id", "slice_id"),
            registry=self.registry,
        )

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

    @staticmethod
    def _clamp_ratio(value: float) -> float:
        if value <= 0.0:
            return 0.0
        if value >= 1.0:
            return 1.0
        return float(value)

    def register_placement(self, plan: PlacementPlan) -> None:
        """Populate static LNC allocation gauges and initialize all 4 mesh gauges at 0.0."""
        self._pool_slices.clear()
        for slc in plan.slices:
            lnc_count = sum(len(stage.lnc_ids) for stage in slc.stages)
            self.slice_lnc_allocated.labels(
                slice_id=slc.slice_id,
                pool_id=slc.pool_id,
                model_id=slc.model_id,
            ).set(float(lnc_count))
            self._pool_slices.setdefault(slc.pool_id, []).append((slc.slice_id, slc.model_id))
            self.set_slice_runtime_metrics(
                model_name=slc.model_id,
                pool_id=slc.pool_id,
                slice_id=slc.slice_id,
                inflight=0.0,
                queue_depth=0.0,
                kv_utilization=0.0,
                prefix_cache_hit_rate=0.0,
            )

    def set_slice_runtime_metrics(
        self,
        *,
        model_name: str,
        pool_id: str,
        slice_id: str,
        inflight: float | None = None,
        queue_depth: float | None = None,
        kv_utilization: float | None = None,
        prefix_cache_hit_rate: float | None = None,
    ) -> None:
        """Update the 4 MagicBoxMesh Prometheus gauges for one concrete slice."""
        labels = {"model_name": model_name, "pool_id": pool_id, "slice_id": slice_id}
        if inflight is not None:
            self.inflight_requests.labels(**labels).set(max(0.0, float(inflight)))
        if queue_depth is not None:
            self.queue_depth.labels(**labels).set(max(0.0, float(queue_depth)))
        if kv_utilization is not None:
            self.kv_cache_utilization.labels(**labels).set(self._clamp_ratio(kv_utilization))
        if prefix_cache_hit_rate is not None:
            self.prefix_cache_hit_rate.labels(**labels).set(
                self._clamp_ratio(prefix_cache_hit_rate)
            )

    def update_pool_runtime_metrics(
        self,
        *,
        pool_id: str,
        inflight: int,
        queue_depth: int,
        kv_utilization: float,
        prefix_cache_hit_rate: float,
    ) -> None:
        """Update the 4 MagicBoxMesh gauges for all slices belonging to ``pool_id``.

        To avoid double-counting when ``promparse.go`` sums ``inflight`` and ``queue_depth``
        across series sharing ``model_name``, additive queue/inflight counts are attributed to
        the pool's primary slice while ratio gauges (KV utilization, prefix hit rate) are
        reflected consistently across every slice of the pool.
        """
        slices = self._pool_slices.get(pool_id, [])
        for idx, (slice_id, model_id) in enumerate(slices):
            self.set_slice_runtime_metrics(
                model_name=model_id,
                pool_id=pool_id,
                slice_id=slice_id,
                inflight=float(inflight) if idx == 0 else 0.0,
                queue_depth=float(queue_depth) if idx == 0 else 0.0,
                kv_utilization=kv_utilization,
                prefix_cache_hit_rate=prefix_cache_hit_rate,
            )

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
