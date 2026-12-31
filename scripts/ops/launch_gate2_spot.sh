#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Safe operator script for launching a bounded Gate 2 trn2.48xlarge Spot instance in us-east-2.
# NEVER auto-executes paid launches without explicit --confirm-launch flag.
set -euo pipefail

REGION="${AWS_REGION:-us-east-2}"
INSTANCE_TYPE="trn2.48xlarge"
MAX_SPOT_USD="${NKI_MAX_SPOT_PRICE_USD:-11.50}"
LAUNCH_TEMPLATE_ID="${NKI_LAUNCH_TEMPLATE_ID:-}"
SCHEDULER_ROLE_ARN="${NKI_TERMINATE_SCHEDULER_ROLE_ARN:-}"
CONFIRM_LAUNCH="false"

usage() {
  cat <<EOF
Usage: $0 [--launch-template-id lt-xxxx] [--scheduler-role-arn arn:aws:iam::...] [--max-spot-usd 11.50] [--confirm-launch]

Safety guards enforced:
  1. Dry-run by default unless --confirm-launch is explicitly passed.
  2. Queries Ubuntu 24.04 SSM AMI in us-east-2 (no hardcoded stale AMI).
  3. Queries live us-east-2 Spot price across AZs and aborts if lowest AZ exceeds \$${MAX_SPOT_USD}/h.
  4. Schedules a 4h15m one-time AWS EventBridge Scheduler EC2 termination kill-switch.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --launch-template-id)
      LAUNCH_TEMPLATE_ID="$2"
      shift 2
      ;;
    --scheduler-role-arn)
      SCHEDULER_ROLE_ARN="$2"
      shift 2
      ;;
    --max-spot-usd)
      MAX_SPOT_USD="$2"
      shift 2
      ;;
    --confirm-launch)
      CONFIRM_LAUNCH="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[launch_gate2_spot] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for cmd in aws python3; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[launch_gate2_spot] ERROR: Required CLI '${cmd}' not found." >&2
    exit 1
  fi
done

echo "[launch_gate2_spot] Querying Ubuntu 24.04 LTS x86_64 AMI via SSM in ${REGION}..."
UBUNTU_AMI="$(aws ssm get-parameter \
  --region "${REGION}" \
  --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id" \
  --query "Parameter.Value" \
  --output text)"
echo "[launch_gate2_spot] Resolved Ubuntu 24.04 AMI: ${UBUNTU_AMI}"

echo "[launch_gate2_spot] Checking live ${INSTANCE_TYPE} Spot prices in ${REGION} (guard <= \$${MAX_SPOT_USD}/h)..."
SPOT_JSON="$(aws ec2 describe-spot-price-history \
  --region "${REGION}" \
  --instance-types "${INSTANCE_TYPE}" \
  --product-descriptions "Linux/UNIX" \
  --max-items 20 \
  --output json)"

BEST_AZ_INFO="$(python3 - "${MAX_SPOT_USD}" "${SPOT_JSON}" <<'PY'
import json
import sys

max_price = float(sys.argv[1])
data = json.loads(sys.argv[2])
history = data.get("SpotPriceHistory", [])
if not history:
    print("ERROR:No SpotPriceHistory returned for trn2.48xlarge in region", file=sys.stderr)
    sys.exit(2)

latest_by_az = {}
for item in history:
    az = item["AvailabilityZone"]
    ts = item["Timestamp"]
    price = float(item["SpotPrice"])
    if az not in latest_by_az or ts > latest_by_az[az][0]:
        latest_by_az[az] = (ts, price)

best_az, (_, best_price) = min(latest_by_az.items(), key=lambda kv: kv[1][1])
print(f"{best_az} {best_price:.4f}")
if best_price > max_price:
    print(
        f"PRICE_SPIKE_GUARD: Lowest AZ {best_az} is ${best_price:.4f}/h > limit ${max_price:.2f}/h",
        file=sys.stderr,
    )
    sys.exit(3)
PY
)"

BEST_AZ="$(awk '{print $1}' <<< "${BEST_AZ_INFO}")"
BEST_PRICE="$(awk '{print $2}' <<< "${BEST_AZ_INFO}")"
echo "[launch_gate2_spot] Spot guard PASS: best AZ=${BEST_AZ} live_price=\$${BEST_PRICE}/h (cap=\$${MAX_SPOT_USD}/h)"

if [[ "${CONFIRM_LAUNCH}" != "true" ]]; then
  echo "[launch_gate2_spot] DRY-RUN COMPLETE (pass --confirm-launch to execute live Spot launch)."
  exit 0
fi

if [[ -z "${LAUNCH_TEMPLATE_ID}" || -z "${SCHEDULER_ROLE_ARN}" ]]; then
  echo "[launch_gate2_spot] ERROR: --launch-template-id and --scheduler-role-arn are required with --confirm-launch." >&2
  exit 2
fi

INSTANCE_ID="$(aws ec2 run-instances \
  --region "${REGION}" \
  --launch-template "LaunchTemplateId=${LAUNCH_TEMPLATE_ID},Version=\$Latest" \
  --image-id "${UBUNTU_AMI}" \
  --placement "AvailabilityZone=${BEST_AZ}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=nki-magic-box-gate2-spot},{Key=Project,Value=nki-magic-box},{Key=Environment,Value=gate2},{Key=MaxRuntimeHours,Value=4}]" \
  --query "Instances[0].InstanceId" \
  --output text)"

echo "[launch_gate2_spot] Launched Spot instance: ${INSTANCE_ID} in ${BEST_AZ}"

TERMINATE_AT="$(python3 - <<'PY'
from datetime import UTC, datetime, timedelta
target = datetime.now(UTC) + timedelta(hours=4, minutes=15)
print(target.strftime("%Y-%m-%dT%H:%M:%S"))
PY
)"

SCHEDULE_NAME="nki-gate2-kill-${INSTANCE_ID}"
aws scheduler create-schedule \
  --region "${REGION}" \
  --name "${SCHEDULE_NAME}" \
  --schedule-expression "at(${TERMINATE_AT})" \
  --schedule-expression-timezone "UTC" \
  --action-after-completion DELETE \
  --flexible-time-window '{"Mode":"OFF"}' \
  --target "{
    \"Arn\": \"arn:aws:scheduler:::aws-sdk:ec2:terminateInstances\",
    \"RoleArn\": \"${SCHEDULER_ROLE_ARN}\",
    \"Input\": \"{\\\"InstanceIds\\\": [\\\"${INSTANCE_ID}\\\"]}\"
  }" >/dev/null

echo "[launch_gate2_spot] EventBridge 4h15m termination safety net armed: ${SCHEDULE_NAME} at ${TERMINATE_AT} UTC"
echo "[launch_gate2_spot] Connect exclusively via SSM Session Manager (zero SSH port 22):"
echo "  aws ssm start-session --region ${REGION} --target ${INSTANCE_ID}"
