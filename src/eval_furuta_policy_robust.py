#!/usr/bin/env python3
"""CPU MuJoCo rollout distribution for one-policy Furuta checkpoints."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from train_td3_one_policy_hold_posthit import Actor, XML, _cpu_obs_from_data, _theta_abs_err_scalar


def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(__file__).resolve().parent / p


def load_actor(path: Path) -> tuple[Actor, float]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
    hidden = int(args.get("hidden", state["net.0.weight"].shape[0]))
    obs_dim = int(state["net.0.weight"].shape[1])
    torque_limit = float(args.get("torque_limit", 3.0))
    actor = Actor(obs_dim=obs_dim, hidden=hidden, torque_limit=torque_limit).cpu().eval()
    actor.load_state_dict(state)
    return actor, torque_limit


@torch.no_grad()
def evaluate_policy(policy: Path, args: argparse.Namespace) -> None:
    actor, torque_limit = load_actor(policy)
    use_prev_u = int(actor.net[0].in_features) == 7
    rng = np.random.default_rng(args.seed)
    model = mujoco.MjModel.from_xml_path(str(XML))
    model.opt.timestep = args.timestep

    max_holds: list[float] = []
    mean_runs: list[float] = []
    afters: list[float] = []
    first_hits: list[float] = []
    final_stables: list[float] = []
    final_errs: list[float] = []
    u_means: list[float] = []
    du_means: list[float] = []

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

        first_hit: int | None = None
        cur_hold = 0
        max_hold = 0
        run_count = 0
        total_stable = 0
        after_count = 0
        stable_after = 0
        prev_stable = False
        prev_u = 0.0
        u_abs: list[float] = []
        du_abs: list[float] = []

        for t in range(args.steps):
            obs_in = _cpu_obs_from_data(data, prev_u / torque_limit if use_prev_u else None)
            action = actor(obs_in).detach().numpy()[0]
            u = float(np.clip(action[0], -torque_limit, torque_limit))
            data.ctrl[0] = u
            u_abs.append(abs(u))
            du_abs.append(abs(u - prev_u))
            prev_u = u
            mujoco.mj_step(model, data)

            theta = float(data.qpos[1])
            err = _theta_abs_err_scalar(theta)
            phid = abs(float(data.qvel[0]))
            thetad = abs(float(data.qvel[1]))
            if first_hit is None and 0.5 * (1.0 - math.cos(theta)) > 0.97 and thetad < args.stable_theta_dot:
                first_hit = t + 1
            stable = err < args.stable_theta_err and thetad < args.stable_theta_dot and phid < args.stable_phi_dot
            if first_hit is not None:
                after_count += 1
                stable_after += int(stable)
                total_stable += int(stable)
                if stable:
                    cur_hold += 1
                    max_hold = max(max_hold, cur_hold)
                    if not prev_stable:
                        run_count += 1
                else:
                    cur_hold = 0
                prev_stable = stable

        final_err = _theta_abs_err_scalar(float(data.qpos[1]))
        final_phid = abs(float(data.qvel[0]))
        final_thetad = abs(float(data.qvel[1]))
        max_holds.append(float(max_hold))
        mean_runs.append(float(total_stable) / max(float(run_count), 1.0))
        afters.append(float(stable_after) / max(float(after_count), 1.0))
        first_hits.append(float(first_hit if first_hit is not None else args.steps))
        final_stables.append(float(final_err < args.stable_theta_err and final_phid < args.stable_phi_dot and final_thetad < args.stable_theta_dot))
        final_errs.append(final_err)
        u_means.append(float(np.mean(u_abs)))
        du_means.append(float(np.mean(du_abs)))

    h = np.asarray(max_holds, dtype=np.float64)
    m = np.asarray(mean_runs, dtype=np.float64)
    after = np.asarray(afters, dtype=np.float64)
    robust_score = (
        0.35 * h.mean()
        + 1.10 * np.median(h)
        + 0.80 * np.percentile(h, 25.0)
        + 1.40 * m.mean()
        + 2500.0 * after.mean()
        + 600.0 * np.mean(h >= 500.0)
        + 1200.0 * np.mean(h >= 1000.0)
        + 1800.0 * np.mean(h >= 2000.0)
        + 700.0 * np.mean(final_stables)
        - 0.15 * h.std()
        - 150.0 * np.mean(final_errs)
    )

    print(f"\npolicy={policy}")
    print(
        f"maxhold_steps mean={h.mean():.1f} med={np.median(h):.1f} p25={np.percentile(h, 25.0):.1f} "
        f"p75={np.percentile(h, 75.0):.1f} min={h.min():.0f} max={h.max():.0f} std={h.std():.1f}"
    )
    print(
        f"maxhold_sec mean={h.mean() * args.timestep:.2f} med={np.median(h) * args.timestep:.2f} "
        f"p25={np.percentile(h, 25.0) * args.timestep:.2f} max={h.max() * args.timestep:.2f}"
    )
    print(
        f"mean_run_sec={m.mean() * args.timestep:.2f} stable_after={after.mean():.3f} "
        f"h5/h10/h20/h30={np.mean(h >= 500.0):.2f}/{np.mean(h >= 1000.0):.2f}/{np.mean(h >= 2000.0):.2f}/{np.mean(h >= 3000.0):.2f}"
    )
    print(
        f"first_hit_sec={np.mean(first_hits) * args.timestep:.2f} final_stable={np.mean(final_stables):.2f} "
        f"final_err={np.mean(final_errs):.3f} |u|={np.mean(u_means):.3f} |du|={np.mean(du_means):.4f} robust_score={robust_score:.1f}"
    )
    print("per_rollout_maxhold_sec=" + " ".join(f"{x * args.timestep:.1f}" for x in h))


def main() -> None:
    p = argparse.ArgumentParser(description="Robust CPU rollout evaluation for Furuta one-policy checkpoints")
    p.add_argument("policies", nargs="+")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--rollouts", type=int, default=40)
    p.add_argument("--jitter", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=20260530)
    p.add_argument("--timestep", type=float, default=0.01)
    p.add_argument("--stable-theta-err", type=float, default=0.20)
    p.add_argument("--stable-theta-dot", type=float, default=1.0)
    p.add_argument("--stable-phi-dot", type=float, default=1.5)
    args = p.parse_args()
    for policy in args.policies:
        evaluate_policy(resolve(policy), args)


if __name__ == "__main__":
    main()
