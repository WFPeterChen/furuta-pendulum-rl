#!/usr/bin/env python3
"""Diagnose Furuta one-policy failure mode: capture vs balance/recovery.

For each policy we run many jittered down-start rollouts and answer:
  1. Failure type: never captured top vs captured-then-drifted.
  2. When a stable streak ends, which variable breaks first (err / thetad / phid)?
  3. Does the controller fight the tilt? mean |u| / |thetad| bucketed by theta_err
     over post-capture steps. If |u| does NOT grow as err grows, the policy is
     passive (does not dare correct) -> supports the "can't maintain after tilt"
     hypothesis.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from train_td3_one_policy_hold_posthit import XML, _cpu_obs_from_data, _theta_abs_err_scalar
from eval_furuta_policy_robust import load_actor, resolve

ERR_BUCKETS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.6), (0.6, math.pi)]


@torch.no_grad()
def diagnose(policy: Path, args: argparse.Namespace) -> None:
    actor, torque_limit = load_actor(policy)
    use_prev_u = int(actor.net[0].in_features) == 7
    rng = np.random.default_rng(args.seed)
    model = mujoco.MjModel.from_xml_path(str(XML))
    model.opt.timestep = args.timestep

    never_captured = 0
    cap_err: list[float] = []      # state at first capture
    cap_thetad: list[float] = []
    cap_phid: list[float] = []
    n_runs: list[float] = []        # number of stable entries after capture (per captured rollout)
    leave_reason = {"err": 0, "thetad": 0, "phid": 0}
    final_class = {"top": 0, "mid": 0, "fallen": 0}  # err<0.2 / <0.6 / else
    recovered = 0                   # rollouts that re-entered stable after leaving
    n_captured = 0

    # post-capture bucketed control effort (aggregated across all rollouts)
    bucket_u = [[] for _ in ERR_BUCKETS]
    bucket_thetad = [[] for _ in ERR_BUCKETS]
    bucket_n = [0 for _ in ERR_BUCKETS]

    for rollout in range(args.rollouts):
        data = mujoco.MjData(model)
        data.qpos[:] = np.array([0.0, 0.0])
        data.qvel[:] = np.array([0.0, 0.0])
        if rollout > 0 and args.jitter > 0.0:
            data.qpos[0] += float(rng.uniform(-math.pi, math.pi))
            data.qpos[1] += float(rng.uniform(-args.jitter, args.jitter))
            data.qvel[0] += float(rng.uniform(-2.0 * args.jitter, 2.0 * args.jitter))
            data.qvel[1] += float(rng.uniform(-2.0 * args.jitter, 2.0 * args.jitter))
        mujoco.mj_forward(model, data)

        first_hit = None
        prev_stable = False
        runs = 0
        left_once = False
        re_entered = False
        prev_u = 0.0

        for t in range(args.steps):
            obs_in = _cpu_obs_from_data(data, prev_u / torque_limit if use_prev_u else None)
            u = float(np.clip(actor(obs_in).detach().numpy()[0][0], -torque_limit, torque_limit))
            data.ctrl[0] = u
            prev_u = u
            mujoco.mj_step(model, data)

            theta = float(data.qpos[1])
            err = _theta_abs_err_scalar(theta)
            phid = abs(float(data.qvel[0]))
            thetad = abs(float(data.qvel[1]))

            if first_hit is None and 0.5 * (1.0 - math.cos(theta)) > 0.97 and thetad < args.stable_theta_dot:
                first_hit = t + 1
                cap_err.append(err)
                cap_thetad.append(thetad)
                cap_phid.append(phid)

            if first_hit is not None:
                stable = err < args.stable_theta_err and thetad < args.stable_theta_dot and phid < args.stable_phi_dot
                # bucket control effort by err for post-capture steps
                for bi, (lo, hi) in enumerate(ERR_BUCKETS):
                    if lo <= err < hi:
                        bucket_u[bi].append(abs(u))
                        bucket_thetad[bi].append(thetad)
                        bucket_n[bi] += 1
                        break
                if stable and not prev_stable:
                    runs += 1
                    if left_once:
                        re_entered = True
                if prev_stable and not stable:
                    # a stable streak just ended -> record which var broke
                    left_once = True
                    over = {
                        "err": err - args.stable_theta_err,
                        "thetad": thetad - args.stable_theta_dot,
                        "phid": phid - args.stable_phi_dot,
                    }
                    # normalize by threshold to compare "how far past"
                    norm = {
                        "err": over["err"] / args.stable_theta_err,
                        "thetad": over["thetad"] / args.stable_theta_dot,
                        "phid": over["phid"] / args.stable_phi_dot,
                    }
                    worst = max(norm, key=norm.get)
                    if norm[worst] > 0:
                        leave_reason[worst] += 1
                prev_stable = stable

        if first_hit is None:
            never_captured += 1
        else:
            n_captured += 1
            n_runs.append(float(runs))
            if re_entered:
                recovered += 1
        ferr = _theta_abs_err_scalar(float(data.qpos[1]))
        if ferr < 0.2:
            final_class["top"] += 1
        elif ferr < 0.6:
            final_class["mid"] += 1
        else:
            final_class["fallen"] += 1

    R = args.rollouts
    print(f"\n=== {policy.name} ===")
    print(f"rollouts={R} never_captured={never_captured} ({never_captured/R:.0%}) captured={n_captured}")
    if cap_err:
        print(
            f"capture_state: err={np.mean(cap_err):.3f} thetad={np.mean(cap_thetad):.3f} "
            f"phid={np.mean(cap_phid):.3f}  (mean over first-hit moments)"
        )
    if n_runs:
        nr = np.asarray(n_runs)
        print(
            f"post_capture stable_entries: mean={nr.mean():.2f} med={np.median(nr):.0f} max={nr.max():.0f}  "
            f"(>1 means it kept falling out and re-entering = oscillating)"
        )
    print(f"recovered_after_leaving={recovered}/{n_captured}  (re-entered stable at least once after dropping out)")
    tot_leave = sum(leave_reason.values())
    if tot_leave:
        print(
            f"leave_reason (which var broke first): "
            f"err={leave_reason['err']} ({leave_reason['err']/tot_leave:.0%})  "
            f"thetad={leave_reason['thetad']} ({leave_reason['thetad']/tot_leave:.0%})  "
            f"phid={leave_reason['phid']} ({leave_reason['phid']/tot_leave:.0%})  [n={tot_leave}]"
        )
    print(f"final_class: top(<0.2)={final_class['top']} mid(<0.6)={final_class['mid']} fallen={final_class['fallen']}")
    print("control-vs-tilt (post-capture, bucketed by theta_err):")
    print("  err_bucket        n        mean|u|     mean|thetad|")
    for bi, (lo, hi) in enumerate(ERR_BUCKETS):
        if bucket_n[bi] > 0:
            mu = float(np.mean(bucket_u[bi]))
            mt = float(np.mean(bucket_thetad[bi]))
            print(f"  [{lo:.2f},{hi:.2f})   {bucket_n[bi]:>7d}    {mu:>7.3f}     {mt:>7.3f}")
        else:
            print(f"  [{lo:.2f},{hi:.2f})   {0:>7d}        -           -")


def main() -> None:
    p = argparse.ArgumentParser(description="Furuta capture-vs-balance failure diagnosis")
    p.add_argument("policies", nargs="+")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--rollouts", type=int, default=60)
    p.add_argument("--jitter", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=20260530)
    p.add_argument("--timestep", type=float, default=0.01)
    p.add_argument("--stable-theta-err", type=float, default=0.20)
    p.add_argument("--stable-theta-dot", type=float, default=1.0)
    p.add_argument("--stable-phi-dot", type=float, default=1.5)
    args = p.parse_args()
    for policy in args.policies:
        diagnose(resolve(policy), args)


if __name__ == "__main__":
    main()
