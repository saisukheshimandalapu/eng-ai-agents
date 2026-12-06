#!/usr/bin/env bash
# Submission 1: ingest the 30 library papers one at a time, committing the kDB after each.
# 2510.13626 (LIBERO-Plus) is held out on purpose: it is the "ingest last" paper of Submission 2.
# Safe to stop and run again: papers in ingest-logs/done.txt are skipped.
set -uo pipefail
cd "$(dirname "$0")"
: "${OPENROUTER_API_KEY:?run: export OPENROUTER_API_KEY=... first}"
export PYDANTIC_AI_NO_BANNER=1
mkdir -p ingest-logs
touch ingest-logs/done.txt

# the kDB is its own git repository (the course's "kDB repository")
if [ ! -d kdb/.git ]; then
  git -C kdb init -q
  git -C kdb add -A
  git -C kdb commit -qm "kdb: seed ontology, before the library is ingested"
fi

PAPERS="2406.09246 2112.03227 2212.06817 2304.13705 2308.12952 2303.04137 2306.03310 2310.08864 2307.15818
2411.19650 2403.12945 2405.12213 2410.07864 2412.14058 2405.05941 2409.12514 2412.10345 2410.24164
2503.22020 2503.19757 2501.09747 2503.14734 2504.19854 2502.19645 2505.19789 2509.09674 2506.01844
2501.15830 2505.06111 2504.16054"

n=0
for id in $PAPERS; do
  n=$((n+1))
  if grep -qx "$id" ingest-logs/done.txt; then echo "[$n/30] $id already done"; continue; fi
  echo "=== [$n/30] $id  $(date '+%H:%M')" | tee -a ingest-logs/run.txt
  uv run kdb ingest "kdb/papers/$id.pdf" 2>&1 | tee -a ingest-logs/run.txt
  status=${PIPESTATUS[0]}
  if [ "$status" -eq 0 ]; then
    echo "$id" >> ingest-logs/done.txt
  else
    echo "$id exit $status" >> ingest-logs/failed.txt
    echo "!!! $id ended with exit $status; continuing" | tee -a ingest-logs/run.txt
  fi
  git -C kdb add -A
  git -C kdb commit -qm "kdb: ingest $id" || true
done
echo "finished $(date '+%H:%M'): $(wc -l < ingest-logs/done.txt) done, $( [ -f ingest-logs/failed.txt ] && wc -l < ingest-logs/failed.txt || echo 0) failed"
uv run okf-validate kdb | tail -3
uv run okf-ground kdb | tail -3
