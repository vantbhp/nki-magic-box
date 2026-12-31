# Gate 2 Silicon Verification Checklist (`trn2.48xlarge`, `us-east-2`)

This runbook defines the exact sequential validation protocol to execute immediately once AWS Service Quota **`L-6B0D517C`** (`All Trn Spot` in `us-east-2`: `384 vCPU` target, `192 vCPU` interim) is approved.

> **Cost Guardrail:** All Gate 2 runs are capped by a dual kill-switch (4h00m host `systemd` timer + 4h15m AWS EventBridge shutdown) and a `$50` AWS Budgets alert defined in [`infra/aws/us-east-2/main.tf`](../infra/aws/us-east-2/main.tf).

---

## Sequential Execution Runbook

### Step 1 — Provision & Host Readiness (SSM Zero-SSH)
```bash
# Verify device visibility, LNC=2 layout, /dev/shm capacity, and zero vllm-neuron contamination
neuron-ls
uv run nki-box doctor --json
df -h /mnt/nvme0 /dev/shm

# Confirm S3 traffic routes over the $0 us-east-2 S3 VPC Gateway Endpoint (zero NAT charges)
aws ec2 describe-vpc-endpoints --region us-east-2 \
  --filters "Name=service-name,Values=com.amazonaws.us-east-2.s3" \
  --query "VpcEndpoints[].{Id:VpcEndpointId,State:State,Type:VpcEndpointType}"
```
- **Pass Criterion:** `16` Trainium2 devices visible (`/dev/neuron0..15`), `64` LNCs at `NEURON_LOGICAL_NC_CONFIG=2`, `/dev/shm` >= `256 GiB`, NVMe scratch mounted at `/mnt/nvme0/nki-box`, `clean_room_zero_vllm_neuron_ok: true`.

### Step 2 — Hydrate Model Weights via `s5cmd` (S3 VPC Gateway Endpoint)
```bash
# Golden Path 2 (fast warm-up, single-chip FP8)
s5cmd --numworkers 32 cp \
  "s3://nki-box-weights-us-east-2/prod/v1/Qwen4-35B-A3B/*" \
  /mnt/nvme0/nki-box/weights/Qwen4-35B-A3B/

# Golden Path 1 (Amazon-FMR/Ergo 1.1T MXFP4 ~626 GB -> NVMe + DDR5 staging)
s5cmd --numworkers 64 cp \
  "s3://nki-box-weights-us-east-2/prod/v1/Amazon-FMR-Ergo-MXFP4/*" \
  /mnt/nvme0/nki-box/weights/Amazon-FMR-Ergo-MXFP4/
```
- **Record:** Wall-clock hydration time (`seconds`) and sustained throughput (`GiB/s`).

### Step 3 — Compile `.neff` Artifacts & Seed RFC 8785 JCS S3 Cache
```bash
# 1. Verify planner strict invariants before compilation
uv run nki-box plan configs/stacks/canonical_10_4_2.yaml --strict
uv run nki-box plan configs/stacks/multi_16x1_qwen4.yaml --strict

# 2. Run on-silicon numerical parity against NumPy golden oracles
uv run pytest -m gate2_trn2 tests/silicon_parity/ -v

# 3. Compile micro-kernels + stage graphs and upload SHA-256 verified .neff cache to S3
NEURON_LOGICAL_NC_CONFIG=2 uv run python scripts/ci/compile_trn2_microkernels.py \
  --allocators linear,coloring --target trn2 --lnc 2 --output-dir build/neff
uv run nki-box cache push configs/stacks/canonical_10_4_2.yaml --cache-dir /mnt/nvme0/nki-box/neff-cache
```
- **Record:** Cold compile duration per stage (`seconds`), warm S3 hydration time (`seconds`), and `.neff` SHA-256 cache hit rate on cold restart.

### Step 4 — Serving Benchmark (`TTFT`, `TPOT`, `tok/s/chip`, `$/1M tokens`)
```bash
# Golden Path 2: Single-chip / 16x1 DP baseline
uv run nki-box up configs/stacks/multi_16x1_qwen4.yaml --host 127.0.0.1 --port 8000
uv run python scripts/bench/run_serving_bench.py \
  --gateway-url http://127.0.0.1:8000 \
  --model qwen4-35b-a3b-fp8-s00 \
  --concurrencies 1 8 16 32 \
  --output benchmarks/results/gate2_16x1_qwen4.json

# Golden Path 1: Amazon-FMR/Ergo MXFP4 on CANONICAL_10_4_2 (PP=5 x TP=8 Snake + Pool B + Pool C)
uv run nki-box up configs/stacks/canonical_10_4_2.yaml --host 127.0.0.1 --port 8000
uv run python scripts/bench/run_serving_bench.py \
  --gateway-url http://127.0.0.1:8000 \
  --model ergo-1.1t-mxfp4 \
  --concurrencies 1 5 12 24 \
  --output benchmarks/results/gate2_canonical_10_4_2_ergo.json
```
- **Record:** Measured `TTFT` (P50/P90), `TPOT` (P50/P90), per-user `tok/s`, aggregate `tok/s/chip`, live EC2 Spot hourly rate (`us-east-2`), and effective `$/1M output tokens`.

### Step 5 — Hardware Trace Capture (`.ntff`) for `neuron-explorer`
```bash
# Capture device trace for mxfp4_moe GEMM and 5-stage Snake decode step
neuron-profile capture \
  -n build/neff/trn2_mxfp4_fused_gemm_bf16_trn2_lnc2_linear.neff \
  -s build/profiles/mxfp4_moe_linear.ntff

neuron-profile view -n build/neff/trn2_mxfp4_fused_gemm_bf16_trn2_lnc2_linear.neff \
  -s build/profiles/mxfp4_moe_linear.ntff --output-format summary-json \
  > build/profiles/mxfp4_moe_linear_summary.json
```
- **Verify:** `SBUF Spill == 0 B`, TensorE MFU %, DMA ↔ GpSimd (`nc_n_gather`) ↔ TensorE (`nc_matmul`) overlap efficiency, and NeuronLink-v3 1-hop transfer latency vs POSIX SHM hop latency (`µs`).

### Step 6 — Spot 2-Minute ITN Chaos & Overflow Failover Test
```bash
# Trigger simulated 2-minute EC2 Spot Interruption Notice while active SSE streams are in flight
# Include `-H "X-Internal-Token: $NKI_BOX_DRAIN_TOKEN"` when NKI_BOX_DRAIN_TOKEN / NKI_BOX_WORKER_TOKEN is set.
curl -X POST http://127.0.0.1:8000/internal/drain \
  -H "Content-Type: application/json" \
  -d '{"drain_timeout_sec": 90}'

# Verify /readyz immediately returns HTTP 503 while in-flight streams finish cleanly
curl -i http://127.0.0.1:8000/readyz
```
- **Pass Criterion:** `0` dropped mid-stream requests during the 90s drain window, immediate HTTP `503` on `/readyz` triggering Layer 3A External Control Plane failover to Bedrock/OpenRouter (with Fail-Closed PII Firewall active), and clean switchback after replacement hydration.

---

## Open Technical Questions for AWS Neuron Team

We warmly invite feedback from the AWS Neuron Compiler / NKI / Solutions Architecture teams on three specific `trn2.48xlarge` (`LNC=2`, `neuronx-cc 2.29`, `nki 0.8.1`) design questions ahead of Gate 2 silicon profiling:

1. **SBUF Tiling (`4.625 MiB / 28 MiB`) for `mxfp4_moe` on `trn2` (`NeuronCore-v3`):**
   Our fused `MXFP4 → FP8/BF16` GEMM primitive (`src/nki_box/kernels/mxfp4/trn2_fused_moe_gemm.py`) uses N-Pair pre-packing + Dual-256 SBUF LUT gathers (`nisa.nc_n_gather` on GpSimd) + 2-slot ping-pong DMA buffers consuming `4.625 MiB` out of the `28 MiB` SBUF budget per LNC=2 core, feeding `nisa.nc_matmul(..., perf_mode=double_row)` in FP8 (or BF16). On `K=8192, N=2048` MoE expert tiles, does GpSimd `nc_n_gather` latency hide completely behind HBM3e (`2.9 TB/s`/chip) + TensorE under `CompileConfig(allocation=Allocation.LINEAR)`, or does AWS Neuron recommend switching to `uint32` Vector-Engine bit-shift decoding at decode batch sizes `B <= 16`?

2. **Static Shape Bucketing on `neuronx-cc` (Cold Compile ~47 min → `< 5 min`):**
   Large 1T-class MoE deployments on `trn2.48xlarge` commonly observe ~30–47 minute cold compile times when sweeping dense `(batch_size, seq_len)` grids. In our 5-stage `PP=5 × TP=8` architecture (`is_block_kv_layout=True`, `pa_block_size=32`, `batch_buckets: [1, 5, 8, 16]`, `--enable-fast-loading-neuron-binaries`), what minimal bucket grid + parallel per-stage compilation strategy (sharing identical middle-stage `.neff` graphs across Stages 1–3) does the Neuron team recommend to pull total cold compile time under `5 minutes` while avoiding excessive padding waste?

3. **`NEURON_RT_VISIBLE_CORES` Behavior with 5-Stage `PP=5 × TP=8` 1-Hop Snake:**
   In `CANONICAL_10_4_2`, Pool A's 5 stages each receive a 100% contiguous `NEURON_RT_VISIBLE_CORES` range (`S0: 16-23`, `S1: 32-39`, `S2: 48-55`, `S3: 56-63`, `S4: 40-47`). To keep all 32 inter-stage P2P transfers strictly 1-hop on the 4×4 2D Torus (`c12→c15 wrap_west d=1`, `c13→c14 east d=1`), Stages 3 and 4 invert their intra-stage chip rank ordering (`[c15, c14]` and `[c11, c10]`). In Phase 1 (5 isolated worker processes via POSIX SHM) vs Phase 2 (single unified `nki_comm` `ncc.collective_permute` communicator across `40` LNCs), are there any Neuron Runtime rank-remapping or collective-communicator constraints we should account for when Stages 3–4 permute rank order inside a contiguous `NEURON_RT_VISIBLE_CORES` slice?
