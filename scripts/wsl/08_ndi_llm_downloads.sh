#!/usr/bin/env bash
# Phase 4 extras (approved by the user 2026-12-01): the NDI SDK for Linux (Scope's NDI output sink needs libndi.so)
# and the LLM director's model. Downloads only; each into its own new directory. Installing libndi needs root (separate
# step, after reading the installer script).
#   tr -d "\r" < scripts/wsl/08_ndi_llm_downloads.sh > ~/dl.sh && bash ~/dl.sh
set -euo pipefail
NDI_DIR="$HOME/downloads/ndi-sdk"
LLM_DIR="$HOME/models/llm"
mkdir -p "$NDI_DIR" "$LLM_DIR"
if [ ! -f "$NDI_DIR/Install_NDI_SDK_v6_Linux.tar.gz" ]; then
  curl -fL --retry 3 -o "$NDI_DIR/Install_NDI_SDK_v6_Linux.tar.gz" \
    https://downloads.ndi.tv/SDK/NDI_SDK_Linux/Install_NDI_SDK_v6_Linux.tar.gz
fi
ls -l "$NDI_DIR"
(cd "$NDI_DIR" && tar -xzf Install_NDI_SDK_v6_Linux.tar.gz && ls -l)
GGUF=qwen2.5-1.5b-instruct-q4_k_m.gguf
if [ ! -f "$LLM_DIR/$GGUF" ]; then
  curl -fL --retry 3 -o "$LLM_DIR/$GGUF.part" \
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/$GGUF"
  mv "$LLM_DIR/$GGUF.part" "$LLM_DIR/$GGUF"
fi
ls -l "$LLM_DIR"
sha256sum "$LLM_DIR/$GGUF"
echo "=== downloads done"
