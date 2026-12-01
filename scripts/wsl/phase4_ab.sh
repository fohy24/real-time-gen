#!/usr/bin/env bash
# Phase 4 A/B variants on the action protocol, one after another (phase4_actions.sh per variant: 3 seeds through
# the plugin, identity, pose, action scores).
#   tr -d "\r" < scripts/wsl/phase4_ab.sh > /tmp/p4ab.sh && \
#     bash /tmp/p4ab.sh "p4c_lib|--set action_library=true" "p4c_librel|--set action_library=true --set release=true"
# Each argument is "<tag prefix>|<run_plugin.py args>". Env as phase4_actions.sh (SEEDS, TIMELINE, SECONDS_).
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/phase4_actions.sh" > /tmp/p4a_ab.sh
for v in "$@"; do
  prefix="${v%%|*}"
  args="${v#*|}"
  echo "##### $prefix: $args"
  PREFIX="$prefix" PLUGIN_ARGS="$args" bash /tmp/p4a_ab.sh
done
echo "##### phase4 ab done"
