#!/usr/bin/env bash
# Install libndi (from the NDI SDK for Linux, extracted by 08_ndi_llm_downloads.sh + the SDK's own installer) into
# /usr/local/lib, where Scope's NDI bindings look (scope/core/ndi/lib.py). Run as root:
#   wsl -d Ubuntu-24.04 -u root -- bash -c 'tr -d "\r" < /mnt/c/git/projects/real-time-gen/scripts/wsl/09_install_libndi.sh | bash'
set -euo pipefail
L="/home/fohy2/downloads/ndi-sdk/NDI SDK for Linux/lib/x86_64-linux-gnu"
SO=$(cd "$L" && ls libndi.so.*.*.* | head -1)
install -m 0755 "$L/$SO" /usr/local/lib/
ln -sf "$SO" /usr/local/lib/libndi.so.6
ln -sf libndi.so.6 /usr/local/lib/libndi.so
ldconfig
ls -l /usr/local/lib/libndi*
ldconfig -p | grep libndi
