#!/usr/bin/env bash
set -euo pipefail

# R39 — FROM SCRATCH (no load, random init), to escape the R19->R34 policy basin
# whose arm-velocity limit cycle proved immune to all fine-tuning (R35-R38).
# Mainstream-referenced design:
#   * Reward = energy-shaped swing-up  +  LQR-style balance (alive bonus minus a
#     pure quadratic state cost). The quadratic well (unlike R34's flat Gaussian
#     peak) keeps a restoring gradient toward zero velocity -> discourages the
#     limit cycle by construction. (Gym Pendulum / ETASR-2025 TD3 RIP / LQR cost.)
#   * Non-terminating long episodes so "balance as long as possible" is rewarded
#     purely by discounted accumulation of the alive bonus (mainstream combined
#     swing-up+balance setup; episodes run to max length).
#   * prev_u in the observation (7-dim) from the start, so damped control and the
#     du penalty are Markovian/learnable.
#   * Vanilla TD3 (no BC, no anchor): actor_loss = -Q. Normal LRs + big exploration.
LOAD=""
STAGE="${STAGE:-scratch_r39_lqr_prevu}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_PREFIX="furuta_td3_one_policy_${STAGE}_${RUN_ID}"
LOG="train_td3_one_policy_${STAGE}_${RUN_ID}.log"
PY="/home/peter/dl_env/bin/python"

printf 'load=%s (from scratch)\nout_prefix=%s\nlog=%s\n' "${LOAD:-<random init>}" "$OUT_PREFIX" "$LOG"
printf 'watch: tail -f %s\n' "$LOG"

"$PY" train_td3_one_policy_hold_posthit.py \
  --out-prefix "$OUT_PREFIX" \
  --obs-prev-u \
  --updates 1000 --num-worlds 8192 --eval-worlds 512 --exact-eval-worlds 0 \
  --cpu-eval-every 20 --cpu-eval-steps 6000 --cpu-eval-rollouts 20 --cpu-eval-jitter 0.02 \
  --collect-steps 8 --gradient-steps 256 --episode-steps 6000 --eval-steps 6000 --eval-every 4 \
  --batch-size 4096 --replay-size 42000000 --random-steps 200000 --teacher-steps 0 \
  --policy-warmup-steps 30 --policy-warmup-log-every 30 \
  --reset-mode down --eval-reset-mode down --reset-theta-noise 0.05 --reset-vel-noise 0.03 \
  --termination-mode none \
  --actor-lr 1e-4 --critic-lr 3e-4 --policy-delay 2 \
  --exploration-noise 0.10 --policy-noise 0.20 --noise-clip 0.50 \
  --actor-start-updates 2240 --actor-anchor-coef 0.0 --actor-bc-coef 0.0 \
  --gamma 0.995 --tau 0.005 \
  --swing-energy-coef 8.0 --swing-energy-floor-coef 1.5 --swing-energy-delta-coef 3.0 \
  --swing-energy-target 1.0 --swing-energy-width 0.35 --swing-energy-delta-scale 0.01 \
  --spin-soft-limit 3.1 --spin-penalty 0.40 \
  --balance-angle 0.58 --phase-blend-width 0.10 \
  --balance-reward-mode lqr --balance-alive-bonus 10.0 --theta-err-coef 15.0 \
  --theta-dot-coef 0.30 --phi-dot-coef 0.40 --arm-angle-coef 0.02 \
  --balance-energy-coef 4.0 --action-coef 0.010 --du-coef 0.050 \
  --reward-clip 15.0 \
  --early-stop-patience 200 --early-stop-min-updates 400 --early-stop-delta 2.0 \
  --hold-best-delta 8.0 --mean-hold-best-delta 4.0 \
  --cpu-hold-best-delta 20.0 --cpu-score-best-delta 30.0 --cpu-robust-best-delta 30.0 \
  --seed 201 \
  2>&1 | tee "$LOG"
