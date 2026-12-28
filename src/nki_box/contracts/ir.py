# SPDX-License-Identifier: Apache-2.0
"""Canonical Inference IR (OpenAI + Anthropic unified) and stack.yaml schema contracts."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

from nki_box.contracts.archetype import QuantFormat
from nki_box.contracts.kernel import KernelPolicy
from nki_box.contracts.placement import PoolRole, PPTransportKind, PresetKind, StaticMailboxBucket

# --- Canonical Inference IR (Shared by OpenAI + Anthropic + Overflow Bridge) ---


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingPart(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: str = ""


class ToolCallPart(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    arguments_json: str


class ToolResultPart(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str
    is_error: bool = False


ContentPart = Annotated[
    TextPart | ThinkingPart | ToolCallPart | ToolResultPart,
    Field(discriminator="type"),
]


class CanonicalMessage(BaseModel):
    role: Literal["user", "assistant", "tool"]
    parts: list[ContentPart]


class CanonicalToolDef(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class SamplingParams(BaseModel):
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_tokens: int = Field(default=1024, ge=1)
    stop_sequences: list[str] = Field(default_factory=list)
    seed: int | None = None


class ThinkingConfig(BaseModel):
    enabled: bool = False
    budget_tokens: int | None = Field(default=None, ge=1)


class CanonicalInferenceRequest(BaseModel):
    request_id: str
    source_protocol: Literal["openai_chat", "openai_completion", "anthropic_messages"]
    model_alias: str
    system_blocks: list[str] = Field(default_factory=list)
    messages: list[CanonicalMessage]
    tools: list[CanonicalToolDef] = Field(default_factory=list)
    tool_choice: Literal["auto", "none", "any"] | str = "auto"
    sampling: SamplingParams = Field(default_factory=SamplingParams)
    thinking: ThinkingConfig = Field(default_factory=ThinkingConfig)
    stream: bool = False
    include_usage: bool = True


class TokenUsage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class StreamStart(BaseModel):
    kind: Literal["stream_start"] = "stream_start"
    request_id: str
    model_alias: str
    backend: str
    pool_id: str | None = None
    kernel_engine: str = "cpu-sim"
    transport: str = "none"
    input_tokens: int = Field(ge=0)


class BlockStart(BaseModel):
    kind: Literal["block_start"] = "block_start"
    index: int = Field(ge=0)
    block_type: Literal["thinking", "text", "tool_use"]
    tool_id: str | None = None
    tool_name: str | None = None


class ThinkingDelta(BaseModel):
    kind: Literal["thinking_delta"] = "thinking_delta"
    index: int = Field(ge=0)
    thinking: str


class ThinkingSignature(BaseModel):
    kind: Literal["thinking_signature"] = "thinking_signature"
    index: int = Field(ge=0)
    signature: str


class TextDelta(BaseModel):
    kind: Literal["text_delta"] = "text_delta"
    index: int = Field(ge=0)
    text: str


class ToolInputDelta(BaseModel):
    kind: Literal["tool_input_delta"] = "tool_input_delta"
    index: int = Field(ge=0)
    partial_json: str


class BlockStop(BaseModel):
    kind: Literal["block_stop"] = "block_stop"
    index: int = Field(ge=0)


class StreamEnd(BaseModel):
    kind: Literal["stream_end"] = "stream_end"
    stop_reason: Literal[
        "end_turn", "max_tokens", "stop_sequence", "tool_use", "aborted_spot_reclaim"
    ]
    usage: TokenUsage


class StreamError(BaseModel):
    kind: Literal["stream_error"] = "stream_error"
    error_type: str
    message: str
    retryable: bool = False


CanonicalStreamChunk = Annotated[
    StreamStart
    | BlockStart
    | ThinkingDelta
    | ThinkingSignature
    | TextDelta
    | ToolInputDelta
    | BlockStop
    | StreamEnd
    | StreamError,
    Field(discriminator="kind"),
]


# --- stack.yaml Configuration Schema (Zero Raw Secrets Permitted) ---


class HardwareStackSection(BaseModel):
    instance_type: str = "trn2.48xlarge"
    lnc_config: Literal[1, 2] = 2
    nvme_scratch_dir: str = "/mnt/nvme0/nki-box"
    ddr5_staging_gib: int = Field(default=1024, ge=0)
    spot_price_source: Literal["aws_ec2_api", "override", "none"] = "aws_ec2_api"
    spot_price_override_usd_hr: float | None = Field(default=None, gt=0.0)


def _default_mailboxes() -> list[StaticMailboxBucket]:
    return ["1MB", "8MB", "32MB"]


class RuntimeStackSection(BaseModel):
    engine: Literal["nxdi_custom"] = "nxdi_custom"
    interstage_transport: PPTransportKind = PPTransportKind.POSIX_SHM_STAGE_WORKERS
    posix_shm_dir: str = "/dev/shm/nki-box"
    nki_comm_mailboxes: list[StaticMailboxBucket] = Field(default_factory=_default_mailboxes)
    min_microbatches: int = Field(default=5, ge=1)
    chunked_prefill_tokens: int = Field(default=1024, ge=128)
    host_kv_offload_gib: int = Field(default=512, ge=0)
    enable_ssm_experimental: bool = False


class HostHubConfig(BaseModel):
    scheduler_cores: str = "0-31"
    plugin_cores: str = "32-127"
    hydrator_io_cores: str = "128-191"
    semantic_router_enabled: bool = True
    vaegis_guard_enabled: bool = True
    vaegis_guard_fail_mode: Literal["fail_closed", "fail_open"] = "fail_closed"
    cpu_reranker_enabled: bool = False


class CacheConfig(BaseModel):
    enabled: bool = True
    s3_uri: str = "s3://nki-box-neff-cache-us-east-2/prod/v1"
    weights_s3_uri: str | None = None
    region: str = "us-east-2"
    require_vpc_endpoint: bool = True
    compression: Literal["zstd", "none"] = "zstd"
    multipart_concurrency: int = Field(default=16, ge=1, le=256)
    verify_sha256: bool = True


class OverflowMapping(BaseModel):
    bedrock_model_id: str | None = None
    openrouter_model_id: str | None = None


class PoolConfig(BaseModel):
    pool_id: str
    role: PoolRole = PoolRole.CUSTOM
    model_id: str
    hf_repo: str
    revision: str = "0000000000000000000000000000000000000000"
    archetype_yaml: str | None = None
    quant_format: QuantFormat = QuantFormat.MXFP4
    kernel_policy: KernelPolicy = KernelPolicy.NKI_FIRST
    chips: int = Field(ge=1, le=16)
    tp: Literal[1, 2, 4, 8, 16, 32, 64] | None = None
    pp: int | None = Field(default=None, ge=1)
    dp: int = Field(default=1, ge=1)
    max_seq_len: int = Field(default=32768, ge=512)
    batch_buckets: list[int] = Field(default_factory=lambda: [1, 5, 8, 16])
    capabilities: list[str] = Field(default_factory=lambda: ["chat", "tools"])
    overflow_mapping: OverflowMapping = Field(default_factory=OverflowMapping)
    # Optional explicit model dimension hints for offline CPU dry-run planning
    num_hidden_layers: int | None = None
    hidden_size: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    num_routed_experts: int | None = None
    num_shared_experts: int | None = None
    weights_gib_override: float | None = None


class ControlPlaneConfig(BaseModel):
    enabled: bool = True
    endpoint_url: str = "https://cp.nki-box.internal"
    worker_token_env: str = "NKI_BOX_WORKER_TOKEN"
    heartbeat_interval_sec: int = Field(default=5, ge=1)
    imds_poll_interval_sec: int = Field(default=2, ge=1)
    drain_timeout_sec: int = Field(default=90, ge=10, le=110)

    @field_validator("worker_token_env")
    @classmethod
    def _validate_env_name(cls, value: str) -> str:
        if not value.isupper() or not value.replace("_", "").isalnum():
            raise ValueError("Secret reference must be an UPPER_SNAKE_CASE env var name, never a literal.")
        return value


class OverflowProviderConfig(BaseModel):
    name: Literal["bedrock", "openrouter"]
    priority: int = Field(ge=1)
    region: str | None = None
    api_key_env: str | None = None
    timeout_ms: int = Field(default=45000, ge=1000)

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None) -> str | None:
        if value is not None and (not value.isupper() or not value.replace("_", "").isalnum()):
            raise ValueError("api_key_env must be an UPPER_SNAKE_CASE env var name, never a raw key.")
        return value


class OverflowConfig(BaseModel):
    enabled: bool = True
    pii_firewall_fail_closed: bool = True
    budget_cap_usd_per_min: float = Field(default=5.0, ge=0.0)
    budget_cap_usd_per_day: float = Field(default=50.0, ge=0.0)
    providers: list[OverflowProviderConfig] = Field(default_factory=list)


class StackMetadata(BaseModel):
    name: str
    preset: PresetKind = PresetKind.CANONICAL_10_4_2
    environment: Literal["development", "staging", "production"] = "development"


class StackConfig(BaseModel):
    apiVersion: Literal["nki-box/v1alpha1"] = "nki-box/v1alpha1"
    kind: Literal["MagicBoxStack"] = "MagicBoxStack"
    metadata: StackMetadata
    hardware: HardwareStackSection = Field(default_factory=HardwareStackSection)
    runtime: RuntimeStackSection = Field(default_factory=RuntimeStackSection)
    host_hub: HostHubConfig = Field(default_factory=HostHubConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    pools: list[PoolConfig] = Field(min_length=1)
    control_plane: ControlPlaneConfig = Field(default_factory=ControlPlaneConfig)
    overflow: OverflowConfig = Field(default_factory=OverflowConfig)
