#!/usr/bin/env bash
# Run as root:  wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/git/projects/real-time-gen/scripts/wsl/01_base_packages.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
apt-get update -qq
apt-get install -y -qq build-essential git git-lfs ffmpeg python3-dev pkg-config curl ca-certificates \
  libgl1 libglib2.0-0
echo "ok: base packages installed"
