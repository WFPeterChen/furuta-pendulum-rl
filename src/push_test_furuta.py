#!/usr/bin/env python3
"""Disturbance / "hand push" robustness test for a Furuta one-policy checkpoint.

A push is modelled as an instantaneous angular-velocity impulse on the pendulum
(qvel[theta] += kick), i.e. a tap on the rod. Two modes:

  video  (default): swing up, settle, then apply a schedule of pushes of growing
          magnitude; render an mp4 and log peak deflection + recovery time per push.
  --sweep        : headless; for each kick magnitude apply one push from a settled
          state and report whether/how fast it recovers -> the recovery envelope.

Handles both 6-dim and 7-dim (prev_u) actors automatically.
"""
from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from train_td3_one_policy_hold_posthit import Actor, XML, _cpu_obs_from_data, _theta_abs_err_scalar
from eval_furuta_policy_robust import load_actor, resolve

STABLE_ERR = 0.20
STABLE_TD = 1.0
STABLE_PD = 1.5
RECOVER_ERR = 0.10  # considered "recovered" when pole error back under this


def make_model(timestep: float = 0.01) -> mujoco.MjModel:
    m = mujoco.MjModel.from_xml_path(str(XML))
    m.opt.timestep = timestep
    return m


def step_policy(actor, data, torque_limit, use_prev_u, prev_u):
    obs = _cpu_obs_from_data(data, prev_u / torque_limit if use_prev_u else None)
    u = float(np.clip(actor(obs).detach().numpy()[0][0], -torque_limit, torque_limit))
    data.ctrl[0] = u
    return u


def settle(actor, model, data, torque_limit, use_prev_u, max_steps, settle_window=50):
    """Swing up and run until the pole has been continuously stable for settle_window steps."""
    prev_u = 0.0
    stable_run = 0
    for t in range(max_steps):
        prev_u = step_policy(actor, data, torque_limit, use_prev_u, prev_u)
        mujoco.mj_step(model, data)
        err = _theta_abs_err_scalar(float(data.qpos[1]))
        td = abs(float(data.qvel[1])); pd = abs(float(data.qvel[0]))
        if err < STABLE_ERR and td < STABLE_TD and pd < STABLE_PD:
            stable_run += 1
            if stable_run >= settle_window:
                return prev_u, t + 1, True
        else:
            stable_run = 0
    return prev_u, max_steps, False


@torch.no_grad()
def sweep(policy: Path, args: argparse.Namespace):
    actor, torque_limit = load_actor(policy)
    use_prev_u = int(actor.net[0].in_features) == 7
    model = make_model(args.timestep)
    print(f"\n=== PUSH SWEEP — {policy.name} (prev_u={use_prev_u}) ===")
    print("kick(rad/s)  recovered  peak_err(rad)  recover_time(s)")
    kicks = [round(k, 2) for k in np.arange(args.kick_start, args.kick_max + 1e-9, args.kick_step)]
    max_recovered = 0.0
    for kick in kicks:
        data = mujoco.MjData(model)
        data.qpos[:] = [0.0, 0.0]; data.qvel[:] = [0.0, 0.0]
        mujoco.mj_forward(model, data)
        prev_u, _, ok = settle(actor, model, data, torque_limit, use_prev_u, args.settle_steps)
        if not ok:
            print(f"  {kick:>6.2f}     (never settled before push)")
            continue
        # apply the push
        data.qvel[1] += kick
        peak_err = 0.0
        recover_t = None
        knocked = False  # only count recovery after the disturbance actually deflects the pole
        for t in range(args.recover_steps):
            prev_u = step_policy(actor, data, torque_limit, use_prev_u, prev_u)
            mujoco.mj_step(model, data)
            err = _theta_abs_err_scalar(float(data.qpos[1]))
            peak_err = max(peak_err, err)
            if err > STABLE_ERR:
                knocked = True
            if knocked and recover_t is None and err < RECOVER_ERR:
                recover_t = (t + 1) * args.timestep
        final_err = _theta_abs_err_scalar(float(data.qpos[1]))
        recovered = final_err < STABLE_ERR
        if recovered:
            max_recovered = kick
        # classify: shrugged off (never knocked past stable band) vs knocked-then-recovered
        if not knocked:
            cls = "held (no loss)"
        elif recovered:
            cls = "knocked->recaught"
        else:
            cls = "LOST"
        rt = f"{recover_t:.2f}" if recover_t is not None else "  -  "
        print(f"  {kick:>6.2f}      {'YES' if recovered else 'NO ':>3}      {peak_err:>6.3f}        {rt:>6}   {cls}")
    print(f"\nMax recoverable pendulum kick: {max_recovered:.2f} rad/s.")
    print("'held (no loss)' = true disturbance rejection (never left stable band);")
    print("'knocked->recaught' = pushed off then swung back up and re-stabilized.")


def _build_schedule(args, rng):
    """Two-segment random schedule: first seg1_until s every seg1_interval s with a
    small (<= seg1_kick_max) kick; afterwards every seg2_interval s with a large
    kick in [seg2_kick_min, seg2_kick_max]. Random sign and magnitude."""
    sched = []
    t = args.seg1_interval
    while t <= args.seg1_until + 1e-6:
        mag = float(rng.uniform(0.5, args.seg1_kick_max))
        sched.append((round(t, 2), mag * (1.0 if rng.random() < 0.5 else -1.0)))
        t += args.seg1_interval
    t = args.seg1_until + args.seg2_interval
    while t <= args.duration - 0.5:
        mag = float(rng.uniform(args.seg2_kick_min, args.seg2_kick_max))
        sched.append((round(t, 2), mag * (1.0 if rng.random() < 0.5 else -1.0)))
        t += args.seg2_interval
    return sched


def _add_force_arrow(scene, tip_xyz, force_dir, kick, base=0.05, scale=0.012, width=0.010):
    """Append an arrow geom whose HEAD is at the application point (pendulum tip),
    pointing along the force direction, length proportional to |kick|."""
    if scene.ngeom >= scene.maxgeom:
        return
    length = base + scale * abs(kick)
    head = np.asarray(tip_xyz, dtype=np.float64)
    tail = head - length * np.asarray(force_dir, dtype=np.float64)
    rgba = np.array([0.10, 0.90, 0.20, 1.0]) if abs(kick) <= 2.0 else np.array([0.95, 0.20, 0.10, 1.0])
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), rgba.astype(np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, tail, head)
    scene.ngeom += 1


@torch.no_grad()
def video(policy: Path, args: argparse.Namespace):
    actor, torque_limit = load_actor(policy)
    use_prev_u = int(actor.net[0].in_features) == 7
    model = make_model(args.timestep)
    data = mujoco.MjData(model)
    data.qpos[:] = [0.0, 0.0]; data.qvel[:] = [0.0, 0.0]
    mujoco.mj_forward(model, data)

    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pendulum_tip")
    hinge_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_hinge")
    rng = np.random.default_rng(args.seed)

    out = Path(args.out).expanduser() if args.out else Path.home() / "视频" / f"furuta_push_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    target_frames = int(round(args.duration * args.fps))
    steps_per_frame = int(round((1.0 / args.fps) / args.timestep))
    prev_u = 0.0

    push_schedule = _build_schedule(args, rng)
    next_push_idx = 0
    cur_event = None
    log = []
    # arrow display state: remaining frames + the signed kick that caused it
    arrow_frames = 0
    arrow_kick = 0.0
    arrow_hold_frames = max(1, int(round(args.arrow_seconds * args.fps)))

    print(f"\n=== PUSH VIDEO — {policy.name} (prev_u={use_prev_u}) ===")
    print("push schedule (s : kick rad/s): " + ", ".join(f"{t:g}:{k:+.2f}" for t, k in push_schedule))

    def tip_and_dir(signed_kick):
        tip = np.array(data.site_xpos[tip_sid], dtype=np.float64)
        axis = np.array(data.xaxis[hinge_jid], dtype=np.float64)
        anchor = np.array(data.xanchor[hinge_jid], dtype=np.float64)
        tangent = np.cross(axis, tip - anchor)
        n = np.linalg.norm(tangent)
        tangent = tangent / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
        return tip, math.copysign(1.0, signed_kick) * tangent

    with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for frame in range(target_frames):
            renderer.update_scene(data, camera=args.camera)
            if arrow_frames > 0:
                tip, fdir = tip_and_dir(arrow_kick)
                _add_force_arrow(renderer.scene, tip, fdir, arrow_kick)
                arrow_frames -= 1
            writer.append_data(renderer.render())
            for _ in range(steps_per_frame):
                t_now = data.time
                if next_push_idx < len(push_schedule) and t_now >= push_schedule[next_push_idx][0]:
                    kick = push_schedule[next_push_idx][1]
                    data.qvel[1] += kick
                    arrow_frames = arrow_hold_frames
                    arrow_kick = kick
                    if cur_event is not None:
                        log.append(cur_event)
                    cur_event = {"t": round(t_now, 2), "kick": round(kick, 2), "peak_err": 0.0,
                                 "recover_t": None, "knocked": False}
                    next_push_idx += 1
                prev_u = step_policy(actor, data, torque_limit, use_prev_u, prev_u)
                mujoco.mj_step(model, data)
                if cur_event is not None:
                    err = _theta_abs_err_scalar(float(data.qpos[1]))
                    cur_event["peak_err"] = max(cur_event["peak_err"], err)
                    if err > STABLE_ERR:
                        cur_event["knocked"] = True
                    if cur_event["knocked"] and cur_event["recover_t"] is None and err < RECOVER_ERR:
                        cur_event["recover_t"] = round(data.time - cur_event["t"], 2)
    if cur_event is not None:
        log.append(cur_event)

    print(f"\nvideo={out}")
    print("push responses:")
    print("  t(s)  kick(rad/s)  peak_err(rad)  recover_time(s)")
    for e in log:
        if not e.get("knocked"):
            cls = "held (no loss)"
        elif e["recover_t"] is not None:
            cls = f"recaught in {e['recover_t']:.2f}s"
        else:
            cls = "recovering at video end"
        print(f"  {e['t']:>5.1f}   {e['kick']:>6.2f}      {e['peak_err']:>6.3f}     {cls}")
    final_err = _theta_abs_err_scalar(float(data.qpos[1]))
    print(f"final theta_err={final_err:.4f} |phid|={abs(float(data.qvel[0])):.3f} |thetad|={abs(float(data.qvel[1])):.3f}")
    out.with_suffix(".txt").write_text(
        f"video={out}\npolicy={policy}\nschedule={push_schedule}\n" +
        "\n".join(f"t={e['t']} kick={e['kick']} peak_err={e['peak_err']:.3f} "
                  f"knocked={e['knocked']} recover_t={e['recover_t']}" for e in log) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description="Furuta push / disturbance robustness test")
    p.add_argument("policy")
    p.add_argument("--sweep", action="store_true", help="headless recovery-envelope sweep instead of video")
    p.add_argument("--out", default="")
    p.add_argument("--duration", type=float, default=45.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=544)
    p.add_argument("--camera", default="overview")
    p.add_argument("--timestep", type=float, default=0.01)
    p.add_argument("--torque-limit", type=float, default=3.0)
    # video pushes — two-segment random schedule with force arrows
    p.add_argument("--seg1-until", type=float, default=10.0, help="end of the gentle-push segment (s)")
    p.add_argument("--seg1-interval", type=float, default=2.0)
    p.add_argument("--seg1-kick-max", type=float, default=2.0)
    p.add_argument("--seg2-interval", type=float, default=4.0)
    p.add_argument("--seg2-kick-min", type=float, default=2.5)
    p.add_argument("--seg2-kick-max", type=float, default=12.0)
    p.add_argument("--arrow-seconds", type=float, default=0.5, help="how long the force arrow stays on screen after a push")
    p.add_argument("--seed", type=int, default=7)
    # sweep
    p.add_argument("--kick-start", type=float, default=1.0)
    p.add_argument("--kick-max", type=float, default=12.0)
    p.add_argument("--kick-step", type=float, default=1.0)
    p.add_argument("--settle-steps", type=int, default=1200)
    p.add_argument("--recover-steps", type=int, default=600)
    args = p.parse_args()
    pol = resolve(args.policy)
    if args.sweep:
        sweep(pol, args)
    else:
        video(pol, args)


if __name__ == "__main__":
    main()
