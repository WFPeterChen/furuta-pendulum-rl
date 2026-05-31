#!/usr/bin/env python3
"""Render and score a single Furuta policy from down without hybrid switching."""

from __future__ import annotations

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
XML = HERE / "furuta_pendulum.xml"


class Actor(nn.Module):
    def __init__(self, obs_dim: int = 6, hidden: int = 256, torque_limit: float = 3.0):
        super().__init__()
        self.torque_limit = float(torque_limit)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.torque_limit * torch.tanh(self.net(obs))


def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else HERE / p


def load_actor(path: Path, device: torch.device, torque_limit: float) -> Actor:
    ckpt = torch.load(path, map_location=device)
    state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
    hidden = int(state["net.0.weight"].shape[0])
    obs_dim = int(state["net.0.weight"].shape[1])
    actor = Actor(obs_dim=obs_dim, hidden=hidden, torque_limit=torque_limit).to(device)
    actor.load_state_dict(state)
    actor.eval()
    return actor


def obs_from_data(data: mujoco.MjData, prev_u_norm: float | None = None) -> torch.Tensor:
    phi = float(data.qpos[0]); theta = float(data.qpos[1])
    feats = [math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta), float(data.qvel[0]) / 8.0, float(data.qvel[1]) / 12.0]
    if prev_u_norm is not None:
        feats.append(float(prev_u_norm))
    return torch.tensor([feats], dtype=torch.float32)


def theta_err(theta: float) -> float:
    return abs(math.atan2(math.sin(theta - math.pi), math.cos(theta - math.pi)))


def energy_norm(theta: float, theta_dot: float, model: mujoco.MjModel) -> float:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pendulum")
    mass = float(model.body_mass[body_id]) if body_id >= 0 else 0.06
    length = 0.20
    gravity = abs(float(model.opt.gravity[2]))
    inertia = mass * length * length
    denom = max(2.0 * mass * gravity * length, 1e-9)
    return (mass * gravity * length * (1.0 - math.cos(theta)) + 0.5 * inertia * theta_dot * theta_dot) / denom


def main() -> None:
    p = argparse.ArgumentParser(description="Headless one-policy Furuta renderer")
    p.add_argument("--policy", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=544)
    p.add_argument("--camera", default="overview")
    p.add_argument("--torque-limit", type=float, default=3.0)
    p.add_argument("--stable-theta-err", type=float, default=0.20)
    p.add_argument("--stable-theta-dot", type=float, default=1.0)
    p.add_argument("--stable-phi-dot", type=float, default=1.5)
    args = p.parse_args()

    out = Path(args.out).expanduser() if args.out else Path.home() / "视频" / f"furuta_one_policy_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = load_actor(resolve(args.policy), device, args.torque_limit)

    model = mujoco.MjModel.from_xml_path(str(XML))
    model.opt.timestep = 0.01
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    data.qpos[:] = np.array([0.0, 0.0])
    data.qvel[:] = np.array([0.0, 0.0])
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    target_frames = int(round(args.duration * args.fps))
    metrics: list[str] = []
    stable_flags: list[bool] = []
    first_stable_time: float | None = None
    max_streak = 0
    cur_streak = 0
    stable_after_first = 0
    samples_after_first = 0
    use_prev_u = int(actor.net[0].in_features) == 7
    prev_u = 0.0

    with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for frame in range(target_frames):
            renderer.update_scene(data, camera=args.camera)
            writer.append_data(renderer.render())
            next_time = (frame + 1) / args.fps
            while data.time + 0.5 * model.opt.timestep < next_time:
                with torch.no_grad():
                    obs_in = obs_from_data(data, prev_u / args.torque_limit if use_prev_u else None).to(device)
                    action = actor(obs_in).detach().cpu().numpy()[0]
                u = float(np.clip(action[0], -args.torque_limit, args.torque_limit))
                data.ctrl[0] = u
                prev_u = u
                mujoco.mj_step(model, data)

            err = theta_err(float(data.qpos[1]))
            phid = abs(float(data.qvel[0])); thetad = abs(float(data.qvel[1]))
            stable = err < args.stable_theta_err and thetad < args.stable_theta_dot and phid < args.stable_phi_dot
            stable_flags.append(stable)
            if stable:
                cur_streak += 1
                max_streak = max(max_streak, cur_streak)
                if first_stable_time is None:
                    first_stable_time = float(data.time)
            else:
                cur_streak = 0
            if first_stable_time is not None:
                samples_after_first += 1
                stable_after_first += int(stable)
            if frame % args.fps == 0:
                metrics.append(f"{data.time:.3f},{err:.6f},{energy_norm(float(data.qpos[1]), float(data.qvel[1]), model):.6f},{phid:.6f},{thetad:.6f},{abs(float(data.ctrl[0])):.6f},{int(stable)}")

    max_hold = max_streak / args.fps
    stable_ratio_after = stable_after_first / max(samples_after_first, 1)
    stable_ratio_all = sum(stable_flags) / max(len(stable_flags), 1)
    final = (
        f"video={out}\npolicy={resolve(args.policy)}\n"
        f"duration={args.duration:.1f}s fps={args.fps} frames={target_frames}\n"
        f"stable_cond theta_err<{args.stable_theta_err} |thetad|<{args.stable_theta_dot} |phid|<{args.stable_phi_dot}\n"
        f"first_stable_time={first_stable_time if first_stable_time is not None else 'None'} max_continuous_hold={max_hold:.3f}s "
        f"stable_ratio_all={stable_ratio_all:.3f} stable_ratio_after_first={stable_ratio_after:.3f}\n"
        f"final theta_err={theta_err(float(data.qpos[1])):.4f} E_norm={energy_norm(float(data.qpos[1]), float(data.qvel[1]), model):.4f} "
        f"|phid|={abs(float(data.qvel[0])):.4f} |thetad|={abs(float(data.qvel[1])):.4f} |u|={abs(float(data.ctrl[0])):.4f}\n"
    )
    print(final, flush=True)
    out.with_suffix(".txt").write_text(final + "\nmetrics(time,theta_err,E_norm,abs_phid,abs_thetad,abs_u,stable)=\n" + "\n".join(metrics) + "\n")


if __name__ == "__main__":
    main()
