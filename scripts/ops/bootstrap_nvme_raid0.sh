#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Safe RAID-0 bootstrap for trn2.48xlarge NVMe Instance Store volumes (excludes EBS root).
set -euo pipefail

MOUNT_POINT="${NKI_NVME_MOUNT:-/mnt/nvme0}"
RAID_DEV="${NKI_RAID_DEV:-/dev/md0}"
OWNER_USER="${SUDO_USER:-ubuntu}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[bootstrap_nvme_raid0] ERROR: Must run as root (sudo)." >&2
  exit 1
fi

for cmd in nvme mdadm mkfs.xfs lsblk findmnt; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[bootstrap_nvme_raid0] ERROR: Required tool '${cmd}' is missing." >&2
    exit 1
  fi
done

if findmnt -rno TARGET "${MOUNT_POINT}" >/dev/null 2>&1; then
  echo "[bootstrap_nvme_raid0] ${MOUNT_POINT} is already mounted; ensuring subdirectories exist."
  mkdir -p "${MOUNT_POINT}/nki-box"/{neff_cache,weights,profiles,tmp}
  chown -R "${OWNER_USER}:${OWNER_USER}" "${MOUNT_POINT}/nki-box"
  exit 0
fi

# Strictly identify Amazon EC2 NVMe Instance Storage devices via `nvme id-ctrl`,
# NEVER blindly formatting /dev/nvme0n1 (which may be the EBS root disk).
ROOT_SOURCE="$(findmnt -no SOURCE /)"
ROOT_PKNAME="$(lsblk -no PKNAME "${ROOT_SOURCE}" 2>/dev/null || true)"

INSTANCE_DEVS=()
for dev in /dev/nvme*n1; do
  [[ -b "${dev}" ]] || continue
  base_name="$(basename "${dev}")"
  if [[ -n "${ROOT_PKNAME}" && "${base_name}" == "${ROOT_PKNAME}" ]]; then
    continue
  fi
  model="$(nvme id-ctrl "${dev}" 2>/dev/null | awk -F: '/^mn[[:space:]]*:/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')"
  if [[ "${model}" == *"Amazon EC2 NVMe Instance Storage"* ]]; then
    # Verify device has no mounted partitions
    if lsblk -no MOUNTPOINT "${dev}" | grep -q '[^[:space:]]'; then
      echo "[bootstrap_nvme_raid0] Skipping already-mounted NVMe device: ${dev}"
      continue
    fi
    INSTANCE_DEVS+=("${dev}")
  fi
done

DEV_COUNT="${#INSTANCE_DEVS[@]}"
if [[ "${DEV_COUNT}" -eq 0 ]]; then
  echo "[bootstrap_nvme_raid0] ERROR: Zero unmounted EC2 NVMe Instance Storage volumes found." >&2
  exit 1
fi

echo "[bootstrap_nvme_raid0] Discovered ${DEV_COUNT} EC2 NVMe Instance Store device(s): ${INSTANCE_DEVS[*]}"

if [[ "${DEV_COUNT}" -eq 1 ]]; then
  TARGET_DEV="${INSTANCE_DEVS[0]}"
else
  mdadm --create --verbose "${RAID_DEV}" \
    --level=0 \
    --raid-devices="${DEV_COUNT}" \
    --chunk=256 \
    "${INSTANCE_DEVS[@]}"
  TARGET_DEV="${RAID_DEV}"
fi

mkfs.xfs -f "${TARGET_DEV}"
mkdir -p "${MOUNT_POINT}"
mount -o noatime,nodiratime,discard "${TARGET_DEV}" "${MOUNT_POINT}"

mkdir -p "${MOUNT_POINT}/nki-box"/{neff_cache,weights,profiles,tmp}
chown -R "${OWNER_USER}:${OWNER_USER}" "${MOUNT_POINT}/nki-box"

echo "[bootstrap_nvme_raid0] Mounted ${TARGET_DEV} -> ${MOUNT_POINT}:"
df -h "${MOUNT_POINT}"
echo "[bootstrap_nvme_raid0] /dev/shm capacity (used by Phase 1 POSIX SHM PP transport):"
df -h /dev/shm
