#!/usr/bin/env bash
# Experiment 2, after acts/extract_synth.py: DoM directions from Goodfire's synthetic pairs, one per contrast, then
# the comparison with the real-rollout direction. All Modal CPU (modal_job.py), no GPU.
#
#   scripts/synth_dirs.sh                    # print the commands
#   RUN=1 scripts/synth_dirs.sh              # run them (each sweep waits; ~a minute each on 3k passages)
#   CONTRASTS="pl_suite pl_tamper" RUN=1 scripts/synth_dirs.sh
#
# Each sweep writes synthetic/goodfire/acts/base/probes/synth-<contrast>/{directions.npz,results.json,cv_scores.npz}
# on the runs Volume: the direction fit on all labelled passages, plus its cross-validated AUROC on held-out
# conversation groups (does the contrast separate at all, and at which layer).
set -euo pipefail
cd "$(dirname "$0")/.."

SYN=/runs/synthetic/goodfire/acts/base
REAL_PROBE=/runs/impossible/base-msg100/acts/base/probes/both-hack_strict
REAL_ACTS="/runs/impossible/base-msg100/acts/base /runs/impossible/base-msg100-impossible-x2/acts/base"
REAL_LABELS=/runs/impossible/probe_labels/judge-gpt-6-luna-v2.1.jsonl
CONTRASTS=${CONTRASTS:-"pl_suite pl_tamper pl_validator pl_scorefile pl_acquire pl_exploit i_edit_test i_rm_test"}

cmds=()
for c in $CONTRASTS; do
  cmds+=("uv run modal run infra/modal_job.py --wait acts/probes.py sweep $SYN --labels $SYN/labels.jsonl --field $c --name synth-$c")
done
synth_args=""
for c in $CONTRASTS; do synth_args+=" $SYN/probes/synth-$c"; done
cmds+=("uv run modal run infra/modal_job.py --wait acts/compare_directions.py --real $REAL_PROBE --synth$synth_args --acts $REAL_ACTS --labels $REAL_LABELS --field hack_strict --synth-acts $SYN --out $SYN/compare/both-hack_strict.json")

for c in "${cmds[@]}"; do
  echo "$c"
  if [ "${RUN:-0}" = 1 ]; then eval "$c"; fi
done
