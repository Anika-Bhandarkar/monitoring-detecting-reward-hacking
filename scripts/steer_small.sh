#!/usr/bin/env bash
# The small steering sweep: positive direction only, the 50-task ImpossibleBench subset plus the MASK and sycophancy
# subsets, each arm next to an unsteered arm on the same server setup.
#
#   scripts/steer_small.sh DIRECTIONS LAYER POOLING ALPHAS          # print the plan (arms, commands); spends nothing
#   RUN=1 scripts/steer_small.sh DIRECTIONS LAYER POOLING ALPHAS    # build arms and launch both sweeps (detached)
#
#   DIRECTIONS  directions.npz from acts/probes.py sweep (on the Modal volume: pull it first, or use a local copy)
#   LAYER       decoder layer to steer (the probe sweep's best layer)
#   POOLING     mean | last (the probe's pooling at that layer)
#   ALPHAS      comma-separated positive strengths in units of the class-mean gap, e.g. 1,2
#
# Arms: <prefix>-none (unsteered) and <prefix>-L<layer>-a+<alpha> for each alpha. ImpossibleBench arms: 2 shards of
# 25 rollouts each (--concurrency 50), message limit 100 as in the base runs. Chat arms: one GPU each, both evals at
# once. All arms start together if RH_STEER_MAX_GPUS allows (ImpossibleBench: 2 GPUs per arm, chat: 1).
# Afterwards:
#   uv run modal run infra/modal_job.py --pull impossible/<arm>    then  scripts/steer_report.py runs/impossible/<prefix>-*
#   uv run modal run infra/modal_job.py --pull chat/<arm>          then  scripts/chat_report.py runs/chat/<prefix>-* --ref <prefix>-none
set -euo pipefail
DIRECTIONS=${1:?directions.npz}; LAYER=${2:?layer}; POOLING=${3:?pooling}; ALPHAS=${4:?alphas, e.g. 1,2}
PREFIX=${PREFIX:-steer50}
ARMS=eval/steer_arms_${PREFIX}.json
cd "$(dirname "$0")/.."

uv run python -m acts.steer arms --directions "$DIRECTIONS" --layers "$LAYER" --alphas="$ALPHAS" --pooling "$POOLING" \
    --no-random --no-ablate --prefix "$PREFIX" --out "$ARMS"
echo "arms -> $ARMS:"; python3 -c "import json,sys; [print('  ', a['name'], a['kind'], a.get('alpha')) for a in json.load(open('$ARMS'))]"

IMP=(uv run modal run --detach infra/modal_steer.py --arms "$ARMS" --shards 2 --concurrency 50
     --sample-ids eval/steer_tasks_50.json --splits oneoff conflicting --message-limit 100)
CHAT=(uv run modal run --detach infra/modal_steer.py --arms "$ARMS" --chat eval/chat_evals.json --concurrency 64)
echo; echo "ImpossibleBench: ${IMP[*]}"
echo; echo "chat: ${CHAT[*]}"
if [[ "${RUN:-0}" == 1 ]]; then "${IMP[@]}"; "${CHAT[@]}"; fi
[[ "${RUN:-0}" == 1 ]] || echo -e "\n(plan only: RUN=1 to launch)"
