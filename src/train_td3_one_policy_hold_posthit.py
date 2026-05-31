"""TD3 training for the Furuta / rotary inverted pendulum with MuJoCo Warp.

Observation:
  [cos(phi), sin(phi), cos(theta), sin(theta), phi_dot / 8, theta_dot / 12]
where theta=0 is down and theta=pi is upright.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import warp as wp

HERE = Path(__file__).resolve().parent
XML = HERE / "furuta_pendulum.xml"


class Actor(nn.Module):
    def __init__(self, obs_dim: int = 6, hidden: int = 256, torque_limit: float = 3.0):
        super().__init__()
        self.torque_limit = float(torque_limit)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.torque_limit * torch.tanh(self.net(obs))


class Critic(nn.Module):
    def __init__(self, obs_dim: int = 6, hidden: int = 256, torque_limit: float = 3.0):
        super().__init__()
        self.torque_limit = float(torque_limit)
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def _in(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.cat((obs, action / self.torque_limit), dim=-1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._in(obs, action)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_value(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.q1(self._in(obs, action)).squeeze(-1)


class ActorOnly(nn.Module):
    def __init__(self, actor: Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def _migrate_actor_sd(sd: dict, target_obs_dim: int) -> dict:
    """Migrate an actor state_dict to a larger obs_dim by zero-padding the new
    input columns of the first linear layer. Used to warm-start a prev_u (7-dim)
    actor from a 6-dim checkpoint: the prev_u column starts at zero, so the
    migrated policy is initially identical to the source, then learns to use it."""
    w = sd.get("net.0.weight")
    if w is None or w.shape[1] >= target_obs_dim:
        return sd
    pad = torch.zeros((w.shape[0], target_obs_dim - w.shape[1]), dtype=w.dtype, device=w.device)
    out = dict(sd)
    out["net.0.weight"] = torch.cat((w, pad), dim=1)
    return out


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.action = torch.empty((capacity, action_dim), dtype=torch.float32, device=device)
        self.reward = torch.empty(capacity, dtype=torch.float32, device=device)
        self.next_obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.done = torch.empty(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add_batch(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        n = obs.shape[0]
        if n >= self.capacity:
            obs = obs[-self.capacity :]
            action = action[-self.capacity :]
            reward = reward[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            done = done[-self.capacity :]
            n = self.capacity
        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl] = obs
            self.action[sl] = action
            self.reward[sl] = reward
            self.next_obs[sl] = next_obs
            self.done[sl] = done
        else:
            first = self.capacity - self.ptr
            self.add_batch(obs[:first], action[:first], reward[:first], next_obs[:first], done[:first])
            self.add_batch(obs[first:], action[first:], reward[first:], next_obs[first:], done[first:])
            return
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.action[idx], self.reward[idx], self.next_obs[idx], self.done[idx]

    def save(self, path: Path) -> None:
        data = {
            "obs": self.obs[: self.size].detach().cpu(),
            "action": self.action[: self.size].detach().cpu(),
            "reward": self.reward[: self.size].detach().cpu(),
            "next_obs": self.next_obs[: self.size].detach().cpu(),
            "done": self.done[: self.size].detach().cpu(),
        }
        torch.save(data, path)

    def load(self, path: Path) -> None:
        data = torch.load(path, map_location="cpu")
        self.add_batch(
            data["obs"].to(self.device),
            data["action"].to(self.device),
            data["reward"].to(self.device),
            data["next_obs"].to(self.device),
            data["done"].to(self.device),
        )


class FurutaWarpBatch:
    def __init__(
        self,
        num_worlds: int,
        seed: int = 42,
        torque_limit: float = 3.0,
        reset_theta_noise: float = 0.04,
        reset_vel_noise: float = 0.02,
        reset_mode: str = "down",
        obs_prev_u: bool = False,
        tilt_reset_frac: float = 0.0,
        tilt_reset_lo: float = 0.2,
        tilt_reset_hi: float = 0.5,
        tilt_reset_thetadot: float = 3.0,
        tilt_reset_phidot: float = 2.0,
        swing_energy_coef: float = 8.0,
        swing_energy_floor_coef: float = 1.5,
        swing_energy_delta_coef: float = 3.0,
        swing_energy_target: float = 1.0,
        swing_energy_width: float = 0.35,
        swing_energy_delta_scale: float = 0.01,
        spin_soft_limit: float = 4.0,
        spin_penalty: float = 0.15,
        action_coef: float = 0.001,
        du_coef: float = 0.0005,
        balance_angle: float = 0.45,
        phase_blend_width: float = 0.08,
        top_width: float = 0.20,
        top_coef: float = 8.0,
        wide_top_width: float = 0.45,
        wide_top_coef: float = 0.0,
        capture_theta_dot_width: float = 2.5,
        capture_phi_dot_width: float = 2.0,
        capture_coef: float = 0.0,
        stable_coef: float = 25.0,
        stable_theta_dot_width: float = 0.8,
        stable_phi_dot_width: float = 1.2,
        balance_reward_mode: str = "shaped",
        balance_alive_bonus: float = 0.0,
        theta_err_coef: float = 0.0,
        theta_dot_coef: float = 0.02,
        phi_dot_coef: float = 0.02,
        balance_energy_coef: float = 0.0,
        arm_angle_coef: float = 0.02,
        reward_clip: float = 80.0,
        device: str | torch.device = "cuda",
    ):
        if reset_mode not in {"down", "down_exact", "down_tilt", "upright", "high", "mixed", "capture"}:
            raise ValueError(f"unknown reset_mode: {reset_mode}")
        self.num_worlds = int(num_worlds)
        self.torque_limit = float(torque_limit)
        self.reset_theta_noise = float(reset_theta_noise)
        self.reset_vel_noise = float(reset_vel_noise)
        self.reset_mode = reset_mode
        self.obs_prev_u = bool(obs_prev_u)
        self.tilt_reset_frac = float(tilt_reset_frac)
        self.tilt_reset_lo = float(tilt_reset_lo)
        self.tilt_reset_hi = float(tilt_reset_hi)
        self.tilt_reset_thetadot = float(tilt_reset_thetadot)
        self.tilt_reset_phidot = float(tilt_reset_phidot)
        self.swing_energy_coef = float(swing_energy_coef)
        self.swing_energy_floor_coef = float(swing_energy_floor_coef)
        self.swing_energy_delta_coef = float(swing_energy_delta_coef)
        self.swing_energy_target = float(swing_energy_target)
        self.swing_energy_width = float(swing_energy_width)
        self.swing_energy_delta_scale = float(swing_energy_delta_scale)
        self.spin_soft_limit = float(spin_soft_limit)
        self.spin_penalty = float(spin_penalty)
        self.action_coef = float(action_coef)
        self.du_coef = float(du_coef)
        self.balance_angle = float(balance_angle)
        self.phase_blend_width = float(phase_blend_width)
        self.top_width = float(top_width)
        self.top_coef = float(top_coef)
        self.wide_top_width = float(wide_top_width)
        self.wide_top_coef = float(wide_top_coef)
        self.capture_theta_dot_width = float(capture_theta_dot_width)
        self.capture_phi_dot_width = float(capture_phi_dot_width)
        self.capture_coef = float(capture_coef)
        self.stable_coef = float(stable_coef)
        self.stable_theta_dot_width = float(stable_theta_dot_width)
        self.stable_phi_dot_width = float(stable_phi_dot_width)
        self.balance_reward_mode = str(balance_reward_mode)
        self.balance_alive_bonus = float(balance_alive_bonus)
        self.theta_err_coef = float(theta_err_coef)
        self.theta_dot_coef = float(theta_dot_coef)
        self.phi_dot_coef = float(phi_dot_coef)
        self.balance_energy_coef = float(balance_energy_coef)
        self.arm_angle_coef = float(arm_angle_coef)
        self.reward_clip = float(reward_clip)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

        self.mjm = mujoco.MjModel.from_xml_path(str(XML))
        self.mjm.opt.timestep = 0.01
        pendulum_body = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "pendulum")
        if pendulum_body < 0:
            raise RuntimeError("pendulum body not found in MJCF")
        self.gravity = abs(float(self.mjm.opt.gravity[2]))
        self.pendulum_mass = float(self.mjm.body_mass[pendulum_body])
        self.pendulum_com_dist = abs(float(self.mjm.body_ipos[pendulum_body, 2]))
        pendulum_i_com = float(self.mjm.body_inertia[pendulum_body, 0])
        self.pendulum_i_hinge = pendulum_i_com + self.pendulum_mass * self.pendulum_com_dist**2
        self.pendulum_upright_energy = max(2.0 * self.pendulum_mass * self.gravity * self.pendulum_com_dist, 1e-6)
        self.kinetic_norm_coef = 0.5 * self.pendulum_i_hinge / self.pendulum_upright_energy

        self.m = mjw.put_model(self.mjm)
        self.d = mjw.make_data(self.mjm, nworld=self.num_worlds)
        self.prev_u = torch.zeros((self.num_worlds, 1), device=self.device)
        self.prev_energy_norm = torch.zeros(self.num_worlds, device=self.device)
        self.zero_u = torch.zeros((self.num_worlds, 1), device=self.device)
        self.capture_qpos: torch.Tensor | None = None
        self.capture_qvel: torch.Tensor | None = None
        with wp.ScopedCapture() as capture:
            mjw.step(self.m, self.d)
        self.step_graph = capture.graph

    def _copy_to_warp(self, dst, src: torch.Tensor) -> None:
        wp.copy(dst, wp.from_torch(src.contiguous(), dtype=wp.float32))

    def set_capture_states(self, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        if qpos.ndim != 2 or qvel.ndim != 2 or qpos.shape[1] != 2 or qvel.shape[1] != 2:
            raise ValueError("capture qpos/qvel must have shape [N, 2]")
        if qpos.shape[0] == 0 or qvel.shape[0] == 0:
            raise ValueError("capture state set is empty")
        if qpos.shape[0] != qvel.shape[0]:
            raise ValueError("capture qpos/qvel sizes differ")
        self.capture_qpos = qpos.to(self.device, dtype=torch.float32).contiguous()
        self.capture_qvel = qvel.to(self.device, dtype=torch.float32).contiguous()

    def _passive_energy_norm(self, theta: torch.Tensor, theta_dot: torch.Tensor) -> torch.Tensor:
        potential = self.pendulum_mass * self.gravity * self.pendulum_com_dist * (1.0 - torch.cos(theta))
        kinetic = 0.5 * self.pendulum_i_hinge * theta_dot.square()
        return (potential + kinetic) / self.pendulum_upright_energy

    def _sample_reset_state(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        qpos = torch.zeros((n, 2), device=self.device)
        qvel = torch.zeros((n, 2), device=self.device)
        if self.reset_mode == "capture":
            if self.capture_qpos is None or self.capture_qvel is None:
                raise RuntimeError("reset_mode=capture requires loaded or collected capture states")
            idx = torch.randint(0, self.capture_qpos.shape[0], (n,), device=self.device, generator=self.gen)
            qpos = self.capture_qpos[idx].clone()
            qvel = self.capture_qvel[idx].clone()
            qpos[:, 0] += torch.empty(n, device=self.device).uniform_(-0.03, 0.03, generator=self.gen)
            qpos[:, 1] += torch.empty(n, device=self.device).uniform_(-0.03, 0.03, generator=self.gen)
            qvel += torch.empty((n, 2), device=self.device).uniform_(-0.05, 0.05, generator=self.gen)
        elif self.reset_mode == "down_exact":
            # Deterministic validation start: phi=0, theta=0, zero velocities.
            pass
        elif self.reset_mode == "down_tilt":
            # Most worlds start from down (full swing-up); a tilt_reset_frac fraction
            # is injected directly into near-top "about to fall" tilted states so the
            # policy densely practices recovery from the bad starts that form the
            # robustness floor. Arm angle is free; tilt sign is random.
            qpos[:, 0] = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi, generator=self.gen)
            theta_noise = torch.empty(n, device=self.device).uniform_(
                -self.reset_theta_noise, self.reset_theta_noise, generator=self.gen
            )
            is_tilt = torch.rand(n, device=self.device, generator=self.gen) < self.tilt_reset_frac
            side = torch.where(
                torch.rand(n, device=self.device, generator=self.gen) < 0.5,
                torch.full((n,), -1.0, device=self.device),
                torch.full((n,), 1.0, device=self.device),
            )
            tilt_mag = torch.empty(n, device=self.device).uniform_(
                self.tilt_reset_lo, self.tilt_reset_hi, generator=self.gen
            )
            theta_tilt = math.pi + side * tilt_mag
            qpos[:, 1] = torch.where(is_tilt, theta_tilt, theta_noise)
            phi_dot_down = torch.empty(n, device=self.device).uniform_(
                -self.reset_vel_noise, self.reset_vel_noise, generator=self.gen
            )
            theta_dot_down = torch.empty(n, device=self.device).uniform_(
                -self.reset_vel_noise, self.reset_vel_noise, generator=self.gen
            )
            phi_dot_tilt = torch.empty(n, device=self.device).uniform_(
                -self.tilt_reset_phidot, self.tilt_reset_phidot, generator=self.gen
            )
            theta_dot_tilt = torch.empty(n, device=self.device).uniform_(
                -self.tilt_reset_thetadot, self.tilt_reset_thetadot, generator=self.gen
            )
            qvel[:, 0] = torch.where(is_tilt, phi_dot_tilt, phi_dot_down)
            qvel[:, 1] = torch.where(is_tilt, theta_dot_tilt, theta_dot_down)
        else:
            qpos[:, 0] = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi, generator=self.gen)
            theta_noise = torch.empty(n, device=self.device).uniform_(
                -self.reset_theta_noise, self.reset_theta_noise, generator=self.gen
            )
            if self.reset_mode == "down":
                theta = theta_noise
            elif self.reset_mode == "upright":
                theta = math.pi + theta_noise
            elif self.reset_mode == "high":
                side = torch.where(
                    torch.rand(n, device=self.device, generator=self.gen) < 0.5,
                    torch.full((n,), -1.0, device=self.device),
                    torch.full((n,), 1.0, device=self.device),
                )
                theta = side * torch.empty(n, device=self.device).uniform_(0.5 * math.pi, math.pi, generator=self.gen)
            else:
                bucket = torch.rand(n, device=self.device, generator=self.gen)
                side = torch.where(
                    torch.rand(n, device=self.device, generator=self.gen) < 0.5,
                    torch.full((n,), -1.0, device=self.device),
                    torch.full((n,), 1.0, device=self.device),
                )
                high_theta = side * torch.empty(n, device=self.device).uniform_(0.5 * math.pi, math.pi, generator=self.gen)
                theta = torch.where(bucket < 0.33, theta_noise, high_theta)
                theta = torch.where(bucket > 0.66, math.pi + theta_noise, theta)
            qpos[:, 1] = theta
            qvel[:, 0] = torch.empty(n, device=self.device).uniform_(
                -self.reset_vel_noise, self.reset_vel_noise, generator=self.gen
            )
            qvel[:, 1] = torch.empty(n, device=self.device).uniform_(
                -self.reset_vel_noise, self.reset_vel_noise, generator=self.gen
            )
        return qpos, qvel

    def reset(self) -> torch.Tensor:
        mjw.reset_data(self.m, self.d)
        qpos, qvel = self._sample_reset_state(self.num_worlds)
        self._copy_to_warp(self.d.qpos, qpos)
        self._copy_to_warp(self.d.qvel, qvel)
        self._copy_to_warp(self.d.ctrl, self.zero_u)
        mjw.forward(self.m, self.d)
        self.prev_u.zero_()
        self.prev_energy_norm = self._passive_energy_norm(qpos[:, 1], qvel[:, 1]).detach()
        return self.obs()

    def reset_done(self, done: torch.Tensor) -> torch.Tensor:
        done = done.to(device=self.device, dtype=torch.bool)
        if not done.any():
            return self.obs()
        qpos, qvel = self.raw_state()
        qpos = qpos.clone()
        qvel = qvel.clone()
        idx = done.nonzero(as_tuple=False).squeeze(1)
        reset_qpos, reset_qvel = self._sample_reset_state(idx.numel())
        qpos[idx] = reset_qpos
        qvel[idx] = reset_qvel
        self._copy_to_warp(self.d.qpos, qpos)
        self._copy_to_warp(self.d.qvel, qvel)
        ctrl = self.prev_u.clone()
        ctrl[idx] = 0.0
        self._copy_to_warp(self.d.ctrl, ctrl)
        mjw.forward(self.m, self.d)
        self.prev_u[idx] = 0.0
        self.prev_energy_norm[idx] = self._passive_energy_norm(reset_qpos[:, 1], reset_qvel[:, 1]).detach()
        return self.obs()

    def raw_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        return wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)

    def obs(self) -> torch.Tensor:
        qpos, qvel = self.raw_state()
        phi = qpos[:, 0]
        theta = qpos[:, 1]
        base = torch.stack(
            (torch.cos(phi), torch.sin(phi), torch.cos(theta), torch.sin(theta), qvel[:, 0] / 8.0, qvel[:, 1] / 12.0),
            dim=1,
        ).to(dtype=torch.float32)
        if self.obs_prev_u:
            base = torch.cat((base, (self.prev_u / self.torque_limit).to(dtype=torch.float32)), dim=1)
        return base

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        u = action.clamp(-self.torque_limit, self.torque_limit)
        du = u - self.prev_u
        self._copy_to_warp(self.d.ctrl, u.detach())
        wp.capture_launch(self.step_graph)
        self.prev_u = u.detach()

        obs = self.obs()
        qpos, qvel = self.raw_state()
        phi = qpos[:, 0]
        theta = qpos[:, 1]
        phi_dot = qvel[:, 0]
        theta_dot = qvel[:, 1]

        upright = 0.5 * (1.0 - torch.cos(theta))
        theta_err_signed = torch.atan2(torch.sin(theta - math.pi), torch.cos(theta - math.pi))
        theta_err = theta_err_signed.abs()
        arm_err = torch.atan2(torch.sin(phi), torch.cos(phi))
        balance_gate = torch.sigmoid((self.balance_angle - theta_err) / max(self.phase_blend_width, 1e-6))
        swing_gate = 1.0 - balance_gate

        energy_norm = self._passive_energy_norm(theta, theta_dot)
        energy_delta = energy_norm - self.prev_energy_norm
        energy_error = (energy_norm - self.swing_energy_target) / max(self.swing_energy_width, 1e-6)
        target_energy = torch.exp(-energy_error.square())
        energy_floor = (energy_norm / max(self.swing_energy_target, 1e-6)).clamp(0.0, 1.0)
        energy_pump = torch.tanh(torch.relu(energy_delta) / max(self.swing_energy_delta_scale, 1e-6))
        spin_excess = torch.relu(phi_dot.abs() - self.spin_soft_limit).clamp(max=8.0)
        u_norm2 = (u.squeeze(1) / self.torque_limit).square()
        du_norm2 = (du.squeeze(1) / self.torque_limit).square()

        r_swing = (
            self.swing_energy_coef * target_energy
            + self.swing_energy_floor_coef * energy_floor
            + self.swing_energy_delta_coef * energy_pump
            - self.spin_penalty * spin_excess.square()
            - self.action_coef * u_norm2
            - self.du_coef * du_norm2
        )
        top_shape = torch.exp(-((theta_err / max(self.top_width, 1e-6)).square()))
        wide_top_shape = torch.exp(-((theta_err / max(self.wide_top_width, 1e-6)).square()))
        capture_shape = (
            wide_top_shape
            * torch.exp(-((theta_dot / max(self.capture_theta_dot_width, 1e-6)).square()))
            * torch.exp(-((phi_dot / max(self.capture_phi_dot_width, 1e-6)).square()))
        )
        stable_shape = (
            top_shape
            * torch.exp(-((theta_dot / max(self.stable_theta_dot_width, 1e-6)).square()))
            * torch.exp(-((phi_dot / max(self.stable_phi_dot_width, 1e-6)).square()))
        )
        balance_energy_error = (energy_norm - 1.0).square()
        if self.balance_reward_mode == "lqr":
            # Mainstream LQR-style balance cost: a constant alive bonus minus a pure
            # quadratic cost on the full near-top state. Unlike Gaussian shaping, a
            # quadratic well has nonzero gradient everywhere, so it keeps pulling
            # velocities to exact zero -> discourages the arm-velocity limit cycle.
            r_balance = (
                self.balance_alive_bonus
                - self.theta_err_coef * theta_err.square()
                - self.theta_dot_coef * theta_dot.square()
                - self.phi_dot_coef * phi_dot.square()
                - self.balance_energy_coef * balance_energy_error
                - self.arm_angle_coef * arm_err.square()
                - self.action_coef * u_norm2
                - self.du_coef * du_norm2
            )
        else:
            r_balance = (
                self.top_coef * top_shape
                + self.wide_top_coef * wide_top_shape
                + self.capture_coef * capture_shape
                + self.stable_coef * stable_shape
                - self.theta_dot_coef * theta_dot.square()
                - self.phi_dot_coef * phi_dot.square()
                - self.balance_energy_coef * balance_energy_error
                - self.arm_angle_coef * arm_err.square()
                - self.action_coef * u_norm2
                - self.du_coef * du_norm2
            )
        reward = swing_gate * r_swing + balance_gate * r_balance
        reward = reward.clamp(min=-30.0, max=self.reward_clip)
        reward = torch.where(torch.isfinite(obs).all(dim=1), reward, torch.full_like(reward, -10.0))
        self.prev_energy_norm = energy_norm.detach()
        metrics = {
            "upright": upright.detach(),
            "theta_abs_err": theta_err.detach(),
            "arm_abs_err": arm_err.abs().detach(),
            "energy_norm": energy_norm.detach(),
            "energy_delta": energy_delta.detach(),
            "target_energy": target_energy.detach(),
            "energy_pump": energy_pump.detach(),
            "swing_gate": swing_gate.detach(),
            "balance_gate": balance_gate.detach(),
            "top_shape": top_shape.detach(),
            "wide_top_shape": wide_top_shape.detach(),
            "capture_shape": capture_shape.detach(),
            "stable_shape": stable_shape.detach(),
            "balance_energy_error": balance_energy_error.detach(),
            "spin_excess": spin_excess.detach(),
            "u_abs": u.squeeze(1).abs().detach(),
            "du_abs": du.squeeze(1).abs().detach(),
            "theta_dot_abs": theta_dot.abs().detach(),
            "phi_dot_abs": phi_dot.abs().detach(),
            "r_swing": r_swing.detach(),
            "r_balance": r_balance.detach(),
        }
        return obs, reward, metrics


@torch.no_grad()
def teacher_action(
    env: FurutaWarpBatch,
    teacher_mode: str,
    teacher_k: float,
    teacher_kd: float,
    teacher_energy_target: float,
    teacher_energy_width: float,
    teacher_capture_angle: float,
    teacher_capture_kp: float,
    teacher_capture_kd: float,
    teacher_capture_phi_kd: float,
) -> torch.Tensor:
    qpos, qvel = env.raw_state()
    phi = qpos[:, 0]
    theta = qpos[:, 1]
    phi_dot = qvel[:, 0]
    theta_dot = qvel[:, 1]
    energy_norm = env._passive_energy_norm(theta, theta_dot).clamp(max=3.0)
    energy_gain = (float(teacher_energy_target) - energy_norm) / max(float(teacher_energy_width), 1e-6)
    pump_raw = -float(teacher_k) * energy_gain * theta_dot * torch.cos(theta) - float(teacher_kd) * phi_dot
    if teacher_mode == "hybrid":
        theta_err = torch.atan2(torch.sin(theta - math.pi), torch.cos(theta - math.pi))
        arm_err = torch.atan2(torch.sin(phi), torch.cos(phi))
        capture_raw = (
            -float(teacher_capture_kp) * theta_err
            - float(teacher_capture_kd) * theta_dot
            - float(teacher_capture_phi_kd) * phi_dot
            - 0.05 * arm_err
        )
        gate = torch.sigmoid((float(teacher_capture_angle) - theta_err.abs()) / 0.08)
        raw = (1.0 - gate) * pump_raw + gate * capture_raw
    else:
        raw = pump_raw
    return env.torque_limit * torch.tanh(raw).unsqueeze(1)


@torch.no_grad()
def seed_teacher_replay(
    env: FurutaWarpBatch,
    replay: ReplayBuffer,
    steps: int,
    episode_steps: int,
    args: argparse.Namespace,
    log_every: int,
) -> None:
    if steps <= 0:
        return
    obs = env.reset()
    print(f"=== teacher replay: steps={steps} worlds={env.num_worlds} mode={args.teacher_mode} ===", flush=True)
    for t in range(1, steps + 1):
        clean_obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        action = teacher_action(
            env,
            args.teacher_mode,
            args.teacher_k,
            args.teacher_kd,
            args.teacher_energy_target,
            args.teacher_energy_width,
            args.teacher_capture_angle,
            args.teacher_capture_kp,
            args.teacher_capture_kd,
            args.teacher_capture_phi_kd,
        )
        next_obs, reward, metrics = env.step(action)
        done = torch.zeros(env.num_worlds, device=env.device)
        if t % episode_steps == 0:
            done.fill_(1.0)
        replay.add_batch(clean_obs, action.detach(), reward.detach(), torch.nan_to_num(next_obs), done)
        obs = next_obs if done[0].item() == 0.0 else env.reset()
        if t == 1 or t % log_every == 0:
            print(
                f"teacher {t:>5d}/{steps} | buffer={replay.size} | ret_step={reward.mean().item():.3f} | "
                f"up={metrics['upright'].mean().item():.3f} | E={metrics['energy_norm'].mean().item():.3f} | "
                f"top={metrics['top_shape'].mean().item():.3f} | |phid|={metrics['phi_dot_abs'].mean().item():.3f} | "
                f"|u|={metrics['u_abs'].mean().item():.3f}",
                flush=True,
            )


@torch.no_grad()
def collect_capture_states(
    env: FurutaWarpBatch,
    actor: Actor,
    steps: int,
    episode_steps: int,
    theta_err_max: float,
    energy_min: float,
    energy_max: float,
    max_states: int,
    log_every: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if steps <= 0:
        raise ValueError("capture collection steps must be positive")
    obs = env.reset()
    qpos_rows: list[torch.Tensor] = []
    qvel_rows: list[torch.Tensor] = []
    total = 0
    episode_clock = 0
    for step in range(1, steps + 1):
        action = actor(torch.nan_to_num(obs))
        obs, _, metrics = env.step(action)
        qpos, qvel = env.raw_state()
        theta = qpos[:, 1]
        theta_err = torch.atan2(torch.sin(theta - math.pi), torch.cos(theta - math.pi)).abs()
        energy = env._passive_energy_norm(theta, qvel[:, 1])
        mask = (theta_err < theta_err_max) & (energy > energy_min) & (energy < energy_max)
        if mask.any() and total < max_states:
            take_qpos = qpos[mask].detach()
            take_qvel = qvel[mask].detach()
            remaining = max_states - total
            if take_qpos.shape[0] > remaining:
                take_qpos = take_qpos[:remaining]
                take_qvel = take_qvel[:remaining]
            qpos_rows.append(take_qpos)
            qvel_rows.append(take_qvel)
            total += take_qpos.shape[0]
        episode_clock += 1
        if episode_clock >= episode_steps:
            obs = env.reset()
            episode_clock = 0
        if step == 1 or step % log_every == 0 or total >= max_states:
            print(
                f"capture collect {step:>5d}/{steps} | states={total} | "
                f"up={metrics['upright'].mean().item():.3f} | E={metrics['energy_norm'].mean().item():.3f} | "
                f"top={metrics['top_shape'].mean().item():.3f} | stable={metrics['stable_shape'].mean().item():.3f} | "
                f"|phid|={metrics['phi_dot_abs'].mean().item():.3f}",
                flush=True,
            )
        if total >= max_states:
            break
    if not qpos_rows:
        raise RuntimeError("capture collection found no states; loosen thresholds or increase steps")
    return torch.cat(qpos_rows, dim=0), torch.cat(qvel_rows, dim=0)


@torch.no_grad()
def evaluate(env: FurutaWarpBatch, actor: Actor, steps: int) -> dict[str, float]:
    obs = env.reset()
    rows: dict[str, list[torch.Tensor]] = {k: [] for k in [
        "reward", "upright", "theta_abs_err", "arm_abs_err", "energy_norm", "target_energy", "energy_pump",
        "swing_gate", "balance_gate", "top_shape", "wide_top_shape", "capture_shape", "stable_shape",
        "balance_energy_error", "spin_excess", "u_abs", "du_abs",
        "theta_dot_abs", "phi_dot_abs", "r_swing", "r_balance",
    ]}
    first_hit = torch.full((env.num_worlds,), steps + 1, device=env.device, dtype=torch.float32)
    hit_done = torch.zeros(env.num_worlds, device=env.device, dtype=torch.bool)
    for t in range(steps):
        action = actor(torch.nan_to_num(obs))
        obs, reward, metrics = env.step(action)
        rows["reward"].append(reward)
        for key in metrics:
            if key in rows:
                rows[key].append(metrics[key])
        hit = (metrics["upright"] > 0.97) & (metrics["theta_dot_abs"] < 1.0) & (~hit_done)
        first_hit = torch.where(hit, torch.full_like(first_hit, float(t + 1)), first_hit)
        hit_done |= hit
    ts = {k: torch.stack(v) for k, v in rows.items()}
    last_n = min(200, steps)
    stable_last = ((ts["upright"][-last_n:] > 0.97) & (ts["theta_dot_abs"][-last_n:] < 1.0) & (ts["phi_dot_abs"][-last_n:] < 2.0)).float().mean()
    strict_stable = ((ts["theta_abs_err"] < 0.20) & (ts["theta_dot_abs"] < 1.0) & (ts["phi_dot_abs"] < 1.5))
    strict_last = strict_stable[-last_n:].float().mean()
    t_idx = torch.arange(steps, device=env.device, dtype=torch.float32).unsqueeze(1)
    after_hit = hit_done.unsqueeze(0) & (t_idx >= (first_hit - 1.0).unsqueeze(0))
    stable_eval = strict_stable & after_hit
    stable_after_hit = stable_eval[after_hit].float().mean() if after_hit.any() else torch.tensor(0.0, device=env.device)
    cur_hold = torch.zeros(env.num_worlds, device=env.device, dtype=torch.float32)
    max_hold = torch.zeros(env.num_worlds, device=env.device, dtype=torch.float32)
    prev_stable = torch.zeros(env.num_worlds, device=env.device, dtype=torch.bool)
    run_count = torch.zeros(env.num_worlds, device=env.device, dtype=torch.float32)
    total_stable = torch.zeros(env.num_worlds, device=env.device, dtype=torch.float32)
    for stable_t in stable_eval:
        cur_hold = torch.where(stable_t, cur_hold + 1.0, torch.zeros_like(cur_hold))
        max_hold = torch.maximum(max_hold, cur_hold)
        run_count = run_count + (stable_t & (~prev_stable)).float()
        total_stable = total_stable + stable_t.float()
        prev_stable = stable_t
    mean_hold = torch.where(run_count > 0.0, total_stable / run_count.clamp_min(1.0), torch.zeros_like(total_stable))
    return {
        "return": ts["reward"].sum(dim=0).mean().item(),
        "upright": ts["upright"].mean().item(),
        "last_upright": ts["upright"][-last_n:].mean().item(),
        "theta_err": ts["theta_abs_err"].mean().item(),
        "last_theta_err": ts["theta_abs_err"][-last_n:].mean().item(),
        "arm_err": ts["arm_abs_err"].mean().item(),
        "energy": ts["energy_norm"].mean().item(),
        "last_energy": ts["energy_norm"][-last_n:].mean().item(),
        "target_energy": ts["target_energy"].mean().item(),
        "top": ts["top_shape"].mean().item(),
        "last_top": ts["top_shape"][-last_n:].mean().item(),
        "wide_top": ts["wide_top_shape"].mean().item(),
        "last_wide_top": ts["wide_top_shape"][-last_n:].mean().item(),
        "capture": ts["capture_shape"].mean().item(),
        "last_capture": ts["capture_shape"][-last_n:].mean().item(),
        "stable_top": ts["stable_shape"].mean().item(),
        "last_stable_top": ts["stable_shape"][-last_n:].mean().item(),
        "balance_energy_error": ts["balance_energy_error"].mean().item(),
        "stable_last": stable_last.item(),
        "strict_stable_last": strict_last.item(),
        "stable_after_hit": stable_after_hit.item(),
        "mean_hold_frac": (mean_hold / float(max(steps, 1))).mean().item(),
        "mean_hold_steps": mean_hold.mean().item(),
        "max_hold_frac": (max_hold / float(max(steps, 1))).mean().item(),
        "max_hold_steps": max_hold.mean().item(),
        "hold_5s_frac": (max_hold >= 500.0).float().mean().item(),
        "hold_10s_frac": (max_hold >= 1000.0).float().mean().item(),
        "hold_20s_frac": (max_hold >= 2000.0).float().mean().item(),
        "hit_frac": hit_done.float().mean().item(),
        "first_hit": first_hit.clamp_max(steps).mean().item(),
        "phi_dot": ts["phi_dot_abs"].mean().item(),
        "theta_dot": ts["theta_dot_abs"].mean().item(),
        "spin": ts["spin_excess"].mean().item(),
        "u": ts["u_abs"].mean().item(),
        "du": ts["du_abs"].mean().item(),
        "swing_gate": ts["swing_gate"].mean().item(),
        "balance_gate": ts["balance_gate"].mean().item(),
        "r_swing": ts["r_swing"].mean().item(),
        "r_balance": ts["r_balance"].mean().item(),
    }


def score_metrics(metrics: dict[str, float]) -> tuple[float, float]:
    hold = metrics.get("max_hold_frac", 0.0)
    mean_hold = metrics.get("mean_hold_frac", 0.0)
    hold10 = metrics.get("hold_10s_frac", 0.0)
    hold20 = metrics.get("hold_20s_frac", 0.0)
    stable_after = metrics.get("stable_after_hit", 0.0)
    strict_last = metrics.get("strict_stable_last", metrics.get("stable_last", 0.0))
    score = (
        700.0 * metrics["last_upright"]
        + 900.0 * metrics["last_top"]
        + 1200.0 * metrics["last_stable_top"]
        + 1800.0 * metrics["stable_last"]
        + 2600.0 * strict_last
        + 3200.0 * stable_after
        + 3000.0 * hold
        + 2200.0 * mean_hold
        + 900.0 * hold10
        + 1800.0 * hold20
        + 300.0 * metrics["hit_frac"]
        + 200.0 * metrics["target_energy"]
        - 80.0 * metrics["last_theta_err"]
        - 25.0 * metrics["phi_dot"]
        - 120.0 * metrics["spin"]
        - 15.0 * metrics["du"]
    )
    stable_score = (
        3600.0 * strict_last
        + 3600.0 * stable_after
        + 3600.0 * hold
        + 3000.0 * mean_hold
        + 1000.0 * hold10
        + 2200.0 * hold20
        + 2200.0 * metrics["last_stable_top"]
        + 1200.0 * metrics["last_top"]
        + 700.0 * metrics["last_upright"]
        + 200.0 * metrics["hit_frac"]
        - 100.0 * metrics["last_theta_err"]
        - 45.0 * metrics["phi_dot"]
        - 20.0 * metrics["du"]
    )
    return score, stable_score


def exact_score_metrics(metrics: dict[str, float]) -> float:
    hold_steps = metrics.get("max_hold_steps", 0.0)
    mean_hold_steps = metrics.get("mean_hold_steps", 0.0)
    return (
        hold_steps
        + 0.6 * mean_hold_steps
        + 1200.0 * metrics.get("stable_after_hit", 0.0)
        + 300.0 * metrics.get("hold_10s_frac", 0.0)
        + 600.0 * metrics.get("hold_20s_frac", 0.0)
        + 300.0 * metrics.get("strict_stable_last", 0.0)
    )


def cpu_score_metrics(metrics: dict[str, float]) -> float:
    return (
        metrics.get("max_hold_steps", 0.0)
        + 0.7 * metrics.get("mean_hold_steps", 0.0)
        + 1500.0 * metrics.get("stable_after_hit", 0.0)
        + 500.0 * metrics.get("hold_10s_frac", 0.0)
        + 900.0 * metrics.get("hold_20s_frac", 0.0)
        + 700.0 * metrics.get("final_stable_frac", 0.0)
        - 100.0 * metrics.get("final_theta_err", 0.0)
        - 30.0 * metrics.get("final_phi_dot", 0.0)
        - 30.0 * metrics.get("final_theta_dot", 0.0)
    )


def cpu_robust_score_metrics(metrics: dict[str, float]) -> float:
    """Prefer policies that are consistently stable across CPU rollouts."""
    return (
        0.35 * metrics.get("max_hold_steps", 0.0)
        + 1.10 * metrics.get("median_hold_steps", 0.0)
        + 0.80 * metrics.get("p25_hold_steps", 0.0)
        + 1.40 * metrics.get("mean_hold_steps", 0.0)
        + 2500.0 * metrics.get("stable_after_hit", 0.0)
        + 600.0 * metrics.get("hold_5s_frac", 0.0)
        + 1200.0 * metrics.get("hold_10s_frac", 0.0)
        + 1800.0 * metrics.get("hold_20s_frac", 0.0)
        + 700.0 * metrics.get("final_stable_frac", 0.0)
        - 0.15 * metrics.get("hold_std_steps", 0.0)
        - 150.0 * metrics.get("final_theta_err", 0.0)
        - 35.0 * metrics.get("final_phi_dot", 0.0)
        - 35.0 * metrics.get("final_theta_dot", 0.0)
    )


def _theta_abs_err_scalar(theta: float) -> float:
    return abs(math.atan2(math.sin(theta - math.pi), math.cos(theta - math.pi)))


def _cpu_obs_from_data(data: mujoco.MjData, prev_u_norm: float | None = None) -> torch.Tensor:
    phi = float(data.qpos[0])
    theta = float(data.qpos[1])
    feats = [math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta), float(data.qvel[0]) / 8.0, float(data.qvel[1]) / 12.0]
    if prev_u_norm is not None:
        feats.append(float(prev_u_norm))
    return torch.tensor([feats], dtype=torch.float32)


@torch.no_grad()
def cpu_mujoco_evaluate(actor: Actor, args: argparse.Namespace, steps: int, rollouts: int, jitter: float, seed: int) -> dict[str, float]:
    if rollouts <= 0:
        return {}
    in_features = int(actor.net[0].in_features)
    use_prev_u = in_features == 7
    actor_cpu = Actor(obs_dim=in_features, hidden=args.hidden, torque_limit=args.torque_limit).cpu().eval()
    actor_cpu.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()})
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(XML))
    model.opt.timestep = 0.01

    max_holds: list[float] = []
    mean_holds: list[float] = []
    afters: list[float] = []
    first_hits: list[float] = []
    final_errs: list[float] = []
    final_phids: list[float] = []
    final_thetads: list[float] = []
    final_stables: list[float] = []

    for rollout in range(rollouts):
        data = mujoco.MjData(model)
        data.qpos[:] = np.array([0.0, 0.0])
        data.qvel[:] = np.array([0.0, 0.0])
        if rollout > 0 and jitter > 0.0:
            data.qpos[0] += float(rng.uniform(-math.pi, math.pi))
            data.qpos[1] += float(rng.uniform(-jitter, jitter))
            data.qvel[0] += float(rng.uniform(-2.0 * jitter, 2.0 * jitter))
            data.qvel[1] += float(rng.uniform(-2.0 * jitter, 2.0 * jitter))
        mujoco.mj_forward(model, data)

        first_hit: int | None = None
        cur_hold = 0
        max_hold = 0
        run_count = 0
        total_stable = 0
        prev_stable = False
        after_count = 0
        stable_after = 0
        prev_u = 0.0
        for t in range(steps):
            obs_in = _cpu_obs_from_data(data, prev_u / args.torque_limit if use_prev_u else None)
            action = actor_cpu(obs_in).detach().numpy()[0]
            u = float(np.clip(action[0], -args.torque_limit, args.torque_limit))
            data.ctrl[0] = u
            prev_u = u
            mujoco.mj_step(model, data)
            err = _theta_abs_err_scalar(float(data.qpos[1]))
            phid = abs(float(data.qvel[0]))
            thetad = abs(float(data.qvel[1]))
            if first_hit is None and 0.5 * (1.0 - math.cos(float(data.qpos[1]))) > 0.97 and thetad < 1.0:
                first_hit = t + 1
            stable = err < args.post_hit_stable_theta_err and thetad < args.post_hit_stable_theta_dot and phid < args.post_hit_stable_phi_dot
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

        max_holds.append(float(max_hold))
        mean_holds.append(float(total_stable) / max(float(run_count), 1.0))
        afters.append(float(stable_after) / max(float(after_count), 1.0))
        first_hits.append(float(first_hit if first_hit is not None else steps))
        final_errs.append(_theta_abs_err_scalar(float(data.qpos[1])))
        final_phids.append(abs(float(data.qvel[0])))
        final_thetads.append(abs(float(data.qvel[1])))
        final_stables.append(float(final_errs[-1] < args.post_hit_stable_theta_err and final_phids[-1] < args.post_hit_stable_phi_dot and final_thetads[-1] < args.post_hit_stable_theta_dot))

    max_holds_np = np.asarray(max_holds, dtype=np.float64)
    return {
        "max_hold_steps": float(np.mean(max_holds)),
        "best_rollout_hold_steps": float(np.max(max_holds)),
        "min_hold_steps": float(np.min(max_holds_np)),
        "median_hold_steps": float(np.median(max_holds_np)),
        "p25_hold_steps": float(np.percentile(max_holds_np, 25.0)),
        "p75_hold_steps": float(np.percentile(max_holds_np, 75.0)),
        "hold_std_steps": float(np.std(max_holds_np)),
        "mean_hold_steps": float(np.mean(mean_holds)),
        "stable_after_hit": float(np.mean(afters)),
        "hold_5s_frac": float(np.mean(max_holds_np >= 500.0)),
        "hold_10s_frac": float(np.mean(np.asarray(max_holds) >= 1000.0)),
        "hold_20s_frac": float(np.mean(max_holds_np >= 2000.0)),
        "first_hit": float(np.mean(first_hits)),
        "final_theta_err": float(np.mean(final_errs)),
        "final_phi_dot": float(np.mean(final_phids)),
        "final_theta_dot": float(np.mean(final_thetads)),
        "final_stable_frac": float(np.mean(final_stables)),
    }


def soft_update(src: nn.Module, dst: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p, tp in zip(src.parameters(), dst.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def td3_update(
    actor: Actor,
    critic: Critic,
    actor_targ: Actor,
    critic_targ: Critic,
    actor_opt: optim.Optimizer,
    critic_opt: optim.Optimizer,
    replay: ReplayBuffer,
    args: argparse.Namespace,
    total_it: int,
    anchor_actor: Actor | None = None,
) -> dict[str, float]:
    obs, action, reward, next_obs, done = replay.sample(args.batch_size)
    with torch.no_grad():
        noise = (torch.randn_like(action) * args.policy_noise * args.torque_limit).clamp(
            -args.noise_clip * args.torque_limit, args.noise_clip * args.torque_limit
        )
        next_action = (actor_targ(next_obs) + noise).clamp(-args.torque_limit, args.torque_limit)
        tq1, tq2 = critic_targ(next_obs, next_action)
        target_q = reward + args.gamma * (1.0 - done) * torch.minimum(tq1, tq2)
    q1, q2 = critic(obs, action)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
    critic_opt.zero_grad(set_to_none=True)
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), args.grad_clip)
    critic_opt.step()

    actor_loss_value = 0.0
    if total_it > args.actor_start_updates and total_it % args.policy_delay == 0:
        actor_action = actor(obs)
        q_pi = critic.q1_value(obs, actor_action)
        if args.actor_bc_coef > 0.0:
            q_scale = args.actor_q_alpha
            if args.actor_q_normalize:
                q_scale = q_scale / q_pi.detach().abs().mean().clamp_min(1e-6)
            actor_loss = -q_scale * q_pi.mean() + args.actor_bc_coef * F.mse_loss(actor_action, action)
        else:
            actor_loss = -q_pi.mean()
        if anchor_actor is not None and args.actor_anchor_coef > 0.0:
            with torch.no_grad():
                anchor_action = anchor_actor(obs)
            actor_loss = actor_loss + args.actor_anchor_coef * F.mse_loss(actor_action, anchor_action)
        actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
        actor_opt.step()
        soft_update(actor, actor_targ, args.tau)
        soft_update(critic, critic_targ, args.tau)
        actor_loss_value = actor_loss.item()
    return {"critic": critic_loss.item(), "actor": actor_loss_value, "q1": q1.mean().item(), "target_q": target_q.mean().item()}


def positive_limit_exceeded(value: torch.Tensor, limit: float) -> torch.Tensor:
    if limit <= 0.0:
        return torch.zeros_like(value, dtype=torch.bool)
    return value > limit


@torch.no_grad()
def collect_policy_steps(
    env: FurutaWarpBatch,
    actor: Actor,
    replay: ReplayBuffer,
    obs: torch.Tensor,
    episode_clock: torch.Tensor,
    episode_hit: torch.Tensor,
    episode_stable_steps: torch.Tensor,
    args: argparse.Namespace,
    steps: int,
    total_env_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    metric_acc: dict[str, float] = {}
    n = 0
    for _ in range(steps):
        clean_obs = torch.nan_to_num(obs)
        if total_env_steps < args.random_steps:
            action = torch.empty((env.num_worlds, 1), device=env.device).uniform_(
                -args.random_action_scale * args.torque_limit, args.random_action_scale * args.torque_limit, generator=env.gen
            )
        else:
            action = actor(clean_obs)
            noise = torch.randn_like(action) * args.exploration_noise * args.torque_limit
            if args.tilt_explore_scale != 1.0:
                # State-dependent exploration: amplify noise in the "near-top but
                # tilted / about-to-fall" recovery band, while keeping the calm
                # dead-still zone and the swing-up region at base noise.
                cos_theta = clean_obs[:, 2]
                theta_err = torch.arccos(torch.clamp(-cos_theta, -1.0, 1.0))
                theta_dot_abs = (clean_obs[:, 5] * 12.0).abs()
                in_danger = (theta_err < args.tilt_explore_hi) & (
                    (theta_err >= args.tilt_explore_lo) | (theta_dot_abs > args.tilt_explore_veldot)
                )
                scale = torch.where(
                    in_danger,
                    torch.full_like(theta_err, float(args.tilt_explore_scale)),
                    torch.ones_like(theta_err),
                ).unsqueeze(1)
                noise = noise * scale
            action = (action + noise).clamp(-args.torque_limit, args.torque_limit)
        next_obs, reward, metrics = env.step(action)
        episode_clock = episode_clock + 1
        hit_now = (metrics["upright"] > args.terminate_hit_upright) & (
            metrics["theta_dot_abs"] < args.terminate_hit_theta_dot
        )
        episode_hit = episode_hit | hit_now
        post_hit_stable = (
            episode_hit
            & (metrics["theta_abs_err"] < args.post_hit_stable_theta_err)
            & (metrics["theta_dot_abs"] < args.post_hit_stable_theta_dot)
            & (metrics["phi_dot_abs"] < args.post_hit_stable_phi_dot)
        )
        episode_stable_steps = torch.where(
            post_hit_stable,
            episode_stable_steps + 1.0,
            torch.zeros_like(episode_stable_steps),
        )
        if args.post_hit_stable_bonus > 0.0:
            reward = reward + args.post_hit_stable_bonus * post_hit_stable.float()
        if args.post_hit_time_bonus_coef > 0.0:
            stable_seconds = episode_stable_steps * 0.01
            x = stable_seconds / max(args.post_hit_time_bonus_scale, 1e-6)
            if args.post_hit_time_bonus_kind == "linear":
                time_bonus = args.post_hit_time_bonus_coef * x
            elif args.post_hit_time_bonus_kind == "quadratic":
                time_bonus = args.post_hit_time_bonus_coef * x.square()
            elif args.post_hit_time_bonus_kind == "exponential":
                time_bonus = args.post_hit_time_bonus_coef * torch.expm1(x.clamp(max=8.0))
            else:
                raise ValueError(f"unknown post_hit_time_bonus_kind: {args.post_hit_time_bonus_kind}")
            if args.post_hit_time_bonus_cap > 0.0:
                time_bonus = time_bonus.clamp(max=args.post_hit_time_bonus_cap)
            reward = reward + time_bonus * post_hit_stable.float()

        bad = ~torch.isfinite(next_obs).all(dim=1)
        safety = (
            bad
            | positive_limit_exceeded(metrics["phi_dot_abs"], args.terminate_phi_dot)
            | positive_limit_exceeded(metrics["theta_dot_abs"], args.terminate_theta_dot)
            | positive_limit_exceeded(metrics["energy_norm"], args.terminate_energy)
            | positive_limit_exceeded(metrics["arm_abs_err"], args.terminate_arm_angle)
        )
        after_hit_fail = (
            episode_hit
            & (episode_clock >= args.terminate_min_steps)
            & (
                (metrics["theta_abs_err"] > args.terminate_after_hit_theta_err)
                | positive_limit_exceeded(metrics["theta_dot_abs"], args.terminate_after_hit_theta_dot)
            )
        )
        capture_fail = (
            (episode_clock >= args.terminate_min_steps)
            & (
                (metrics["theta_abs_err"] > args.terminate_capture_theta_err)
                | positive_limit_exceeded(metrics["theta_dot_abs"], args.terminate_capture_theta_dot)
            )
        )
        if args.termination_mode == "none":
            terminated = bad
        elif args.termination_mode == "safety":
            terminated = safety
        elif args.termination_mode == "after-hit":
            terminated = safety | after_hit_fail
        elif args.termination_mode == "capture":
            terminated = safety | capture_fail
        else:
            raise ValueError(f"unknown termination_mode: {args.termination_mode}")
        timeout = episode_clock >= args.episode_steps
        done_bool = timeout | terminated
        if args.termination_penalty > 0.0:
            reward = torch.where(terminated, reward - args.termination_penalty, reward)

        replay.add_batch(clean_obs, action.detach(), reward.detach(), torch.nan_to_num(next_obs), done_bool.float())
        obs = torch.nan_to_num(next_obs)
        if done_bool.any():
            obs = env.reset_done(done_bool)
            episode_clock = torch.where(done_bool, torch.zeros_like(episode_clock), episode_clock)
            episode_hit = torch.where(done_bool, torch.zeros_like(episode_hit), episode_hit)
            episode_stable_steps = torch.where(done_bool, torch.zeros_like(episode_stable_steps), episode_stable_steps)
        for key in ["upright", "energy_norm", "top_shape", "stable_shape", "phi_dot_abs", "u_abs", "du_abs", "spin_excess"]:
            metric_acc[key] = metric_acc.get(key, 0.0) + metrics[key].mean().item()
        metric_acc["post_hit_stable_frac"] = metric_acc.get("post_hit_stable_frac", 0.0) + post_hit_stable.float().mean().item()
        metric_acc["stable_streak_s"] = metric_acc.get("stable_streak_s", 0.0) + (episode_stable_steps * 0.01).mean().item()
        metric_acc["done_frac"] = metric_acc.get("done_frac", 0.0) + done_bool.float().mean().item()
        metric_acc["term_frac"] = metric_acc.get("term_frac", 0.0) + terminated.float().mean().item()
        n += 1
        total_env_steps += env.num_worlds
    metric_mean = {k: v / max(n, 1) for k, v in metric_acc.items()}
    return obs, episode_clock, episode_hit, episode_stable_steps, metric_mean


def export_actor(actor: Actor, path: Path, device: torch.device) -> None:
    actor.eval()
    wrapped = ActorOnly(actor).to(device).eval()
    example = torch.zeros(1, int(actor.net[0].in_features), dtype=torch.float32, device=device)
    traced = torch.jit.trace(wrapped, example)
    traced.save(str(path))
    print(f"actor script -> {path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TD3 with MuJoCo Warp for Furuta swing-up")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--num-worlds", type=int, default=1024)
    p.add_argument("--eval-worlds", type=int, default=128)
    p.add_argument("--collect-steps", type=int, default=16)
    p.add_argument("--gradient-steps", type=int, default=64)
    p.add_argument("--episode-steps", type=int, default=1000)
    p.add_argument("--eval-steps", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--early-stop-patience", type=int, default=0, help="stop after this many eval updates without a new best; 0 disables")
    p.add_argument("--early-stop-min-updates", type=int, default=0, help="do not early-stop before this update")
    p.add_argument("--early-stop-delta", type=float, default=1e-6, help="minimum score improvement counted as a new best")
    p.add_argument("--hold-best-delta", type=float, default=1.0, help="minimum max_hold_steps improvement counted as a hold best")
    p.add_argument("--mean-hold-best-delta", type=float, default=1.0, help="minimum mean_hold_steps improvement counted as a mean-hold best")
    p.add_argument("--termination-mode", choices=["none", "safety", "after-hit", "capture"], default="none")
    p.add_argument("--termination-penalty", type=float, default=20.0)
    p.add_argument("--terminate-min-steps", type=int, default=80)
    p.add_argument("--terminate-phi-dot", type=float, default=12.0, help="0 disables this safety termination")
    p.add_argument("--terminate-theta-dot", type=float, default=20.0, help="0 disables this safety termination")
    p.add_argument("--terminate-energy", type=float, default=3.0, help="0 disables this safety termination")
    p.add_argument("--terminate-arm-angle", type=float, default=0.0, help="wrapped arm angle limit; 0 disables")
    p.add_argument("--terminate-hit-upright", type=float, default=0.97)
    p.add_argument("--terminate-hit-theta-dot", type=float, default=1.0)
    p.add_argument("--terminate-after-hit-theta-err", type=float, default=1.1)
    p.add_argument("--terminate-after-hit-theta-dot", type=float, default=8.0, help="0 disables")
    p.add_argument("--terminate-capture-theta-err", type=float, default=1.2)
    p.add_argument("--terminate-capture-theta-dot", type=float, default=8.0, help="0 disables")
    p.add_argument("--post-hit-stable-bonus", type=float, default=0.0, help="extra per-step reward after first hit while strict stable")
    p.add_argument("--post-hit-stable-theta-err", type=float, default=0.20)
    p.add_argument("--post-hit-stable-theta-dot", type=float, default=1.0)
    p.add_argument("--post-hit-stable-phi-dot", type=float, default=1.5)
    p.add_argument("--post-hit-time-bonus-coef", type=float, default=0.0, help="extra reward that grows with consecutive post-hit stable time")
    p.add_argument("--post-hit-time-bonus-kind", choices=["linear", "quadratic", "exponential"], default="quadratic")
    p.add_argument("--post-hit-time-bonus-scale", type=float, default=1.0, help="seconds used to normalize stable streak time")
    p.add_argument("--post-hit-time-bonus-cap", type=float, default=0.0, help="cap for time-growing bonus; 0 disables cap")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--replay-size", type=int, default=1_000_000)
    p.add_argument("--random-steps", type=int, default=0)
    p.add_argument("--random-action-scale", type=float, default=1.0, help="fraction of torque limit used for random exploration actions")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--policy-delay", type=int, default=2)
    p.add_argument("--actor-start-updates", type=int, default=0, help="critic-only TD3 updates before actor optimization")
    p.add_argument("--actor-anchor-coef", type=float, default=0.0, help="MSE penalty keeping actor close to the loaded initial actor")
    p.add_argument("--actor-bc-coef", type=float, default=0.0, help="TD3+BC MSE penalty toward replay-buffer actions")
    p.add_argument("--actor-q-alpha", type=float, default=1.0, help="Q term scale for TD3+BC actor loss")
    p.add_argument("--actor-q-normalize", action="store_true", help="scale TD3+BC Q term by alpha / mean(abs(Q))")
    p.add_argument("--policy-noise", type=float, default=0.2)
    p.add_argument("--noise-clip", type=float, default=0.5)
    p.add_argument("--exploration-noise", type=float, default=0.2)
    # State-dependent exploration: amplify action noise in the near-top tilted
    # ("about to fall") recovery band. scale=1.0 disables (backward compatible).
    p.add_argument("--tilt-explore-scale", type=float, default=1.0)
    p.add_argument("--tilt-explore-lo", type=float, default=0.15)
    p.add_argument("--tilt-explore-hi", type=float, default=0.6)
    p.add_argument("--tilt-explore-veldot", type=float, default=2.0)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--torque-limit", type=float, default=3.0)
    p.add_argument("--reset-mode", choices=["down", "down_exact", "down_tilt", "upright", "high", "mixed", "capture"], default="down")
    p.add_argument("--eval-reset-mode", choices=["down", "down_exact", "down_tilt", "upright", "high", "mixed", "capture", "same"], default="down")
    p.add_argument("--obs-prev-u", action="store_true", help="append previous action (prev_u/torque_limit) as a 7th observation dim")
    p.add_argument("--tilt-reset-frac", type=float, default=0.0, help="down_tilt: fraction of worlds reset into near-top tilted recovery states")
    p.add_argument("--tilt-reset-lo", type=float, default=0.2)
    p.add_argument("--tilt-reset-hi", type=float, default=0.5)
    p.add_argument("--tilt-reset-thetadot", type=float, default=3.0)
    p.add_argument("--tilt-reset-phidot", type=float, default=2.0)
    p.add_argument("--exact-eval-worlds", type=int, default=0, help="optional deterministic down_exact worlds for checkpoint selection")
    p.add_argument("--exact-eval-steps", type=int, default=0, help="steps for deterministic down_exact eval; 0 uses --eval-steps")
    p.add_argument("--exact-hold-best-delta", type=float, default=20.0)
    p.add_argument("--exact-after-best-delta", type=float, default=0.01)
    p.add_argument("--exact-mean-hold-best-delta", type=float, default=10.0)
    p.add_argument("--exact-score-best-delta", type=float, default=50.0)
    p.add_argument("--exact-top-k", type=int, default=0, help="save exact-score top-K candidate checkpoints; 0 disables")
    p.add_argument("--cpu-eval-every", type=int, default=0, help="run no-render CPU MuJoCo validation every N updates; 0 disables")
    p.add_argument("--cpu-eval-steps", type=int, default=6000)
    p.add_argument("--cpu-eval-rollouts", type=int, default=1)
    p.add_argument("--cpu-eval-jitter", type=float, default=0.0)
    p.add_argument("--cpu-score-best-delta", type=float, default=10.0)
    p.add_argument("--cpu-hold-best-delta", type=float, default=10.0)
    p.add_argument("--cpu-robust-best-delta", type=float, default=10.0)
    p.add_argument("--reset-theta-noise", type=float, default=0.04)
    p.add_argument("--reset-vel-noise", type=float, default=0.02)
    p.add_argument("--teacher-steps", type=int, default=400)
    p.add_argument("--teacher-mode", choices=["energy", "hybrid"], default="energy")
    p.add_argument("--teacher-k", type=float, default=12.0)
    p.add_argument("--teacher-kd", type=float, default=0.02)
    p.add_argument("--teacher-energy-target", type=float, default=1.0)
    p.add_argument("--teacher-energy-width", type=float, default=1.0)
    p.add_argument("--teacher-capture-angle", type=float, default=0.45)
    p.add_argument("--teacher-capture-kp", type=float, default=4.0)
    p.add_argument("--teacher-capture-kd", type=float, default=0.8)
    p.add_argument("--teacher-capture-phi-kd", type=float, default=0.15)
    p.add_argument("--teacher-log-every", type=int, default=50)
    p.add_argument("--save-teacher-data", default="")
    p.add_argument("--load-teacher-data", default="")
    p.add_argument("--policy-warmup-steps", type=int, default=0, help="collect loaded-policy transitions before TD3 updates")
    p.add_argument("--policy-warmup-log-every", type=int, default=50)
    p.add_argument("--capture-states", default="", help="optional qpos/qvel capture-state dataset for reset-mode=capture")
    p.add_argument("--eval-capture-states", default="", help="optional separate qpos/qvel dataset for eval-reset-mode=capture")
    p.add_argument("--save-capture-states", default="", help="save collected capture states to this path")
    p.add_argument("--capture-collect-steps", type=int, default=0)
    p.add_argument("--capture-collect-worlds", type=int, default=1024)
    p.add_argument("--capture-max-states", type=int, default=200_000)
    p.add_argument("--capture-theta-err", type=float, default=0.85)
    p.add_argument("--capture-energy-min", type=float, default=0.75)
    p.add_argument("--capture-energy-max", type=float, default=1.35)
    p.add_argument("--capture-log-every", type=int, default=100)
    p.add_argument("--swing-energy-coef", type=float, default=8.0)
    p.add_argument("--swing-energy-floor-coef", type=float, default=1.5)
    p.add_argument("--swing-energy-delta-coef", type=float, default=3.0)
    p.add_argument("--swing-energy-target", type=float, default=1.0)
    p.add_argument("--swing-energy-width", type=float, default=0.35)
    p.add_argument("--swing-energy-delta-scale", type=float, default=0.01)
    p.add_argument("--spin-soft-limit", type=float, default=4.0)
    p.add_argument("--spin-penalty", type=float, default=0.15)
    p.add_argument("--action-coef", type=float, default=0.001)
    p.add_argument("--du-coef", type=float, default=0.0005)
    p.add_argument("--balance-angle", type=float, default=0.45)
    p.add_argument("--phase-blend-width", type=float, default=0.08)
    p.add_argument("--top-width", type=float, default=0.20)
    p.add_argument("--top-coef", type=float, default=8.0)
    p.add_argument("--wide-top-width", type=float, default=0.45)
    p.add_argument("--wide-top-coef", type=float, default=0.0)
    p.add_argument("--capture-theta-dot-width", type=float, default=2.5)
    p.add_argument("--capture-phi-dot-width", type=float, default=2.0)
    p.add_argument("--capture-coef", type=float, default=0.0)
    p.add_argument("--stable-coef", type=float, default=25.0)
    p.add_argument("--stable-theta-dot-width", type=float, default=0.8)
    p.add_argument("--stable-phi-dot-width", type=float, default=1.2)
    p.add_argument("--balance-reward-mode", choices=["shaped", "lqr"], default="shaped",
                   help="balance-phase reward: 'shaped' (Gaussian top/capture/stable) or 'lqr' (alive bonus - quadratic state cost)")
    p.add_argument("--balance-alive-bonus", type=float, default=0.0, help="lqr mode: constant per-step bonus while in balance phase")
    p.add_argument("--theta-err-coef", type=float, default=0.0, help="lqr mode: quadratic penalty on pendulum angle error from upright")
    p.add_argument("--theta-dot-coef", type=float, default=0.02)
    p.add_argument("--phi-dot-coef", type=float, default=0.02)
    p.add_argument("--balance-energy-coef", type=float, default=0.0)
    p.add_argument("--arm-angle-coef", type=float, default=0.02)
    p.add_argument("--reward-clip", type=float, default=80.0)
    p.add_argument("--out-prefix", default="furuta_td3_warp")
    p.add_argument("--load", default="")
    p.add_argument("--load-actor-only", action="store_true", help="load only actor weights from --load and reinitialize critic")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_env(args: argparse.Namespace, worlds: int, seed: int, reset_mode: str, device: torch.device) -> FurutaWarpBatch:
    return FurutaWarpBatch(
        worlds,
        seed=seed,
        torque_limit=args.torque_limit,
        reset_theta_noise=args.reset_theta_noise,
        reset_vel_noise=args.reset_vel_noise,
        reset_mode=reset_mode,
        obs_prev_u=args.obs_prev_u,
        tilt_reset_frac=args.tilt_reset_frac,
        tilt_reset_lo=args.tilt_reset_lo,
        tilt_reset_hi=args.tilt_reset_hi,
        tilt_reset_thetadot=args.tilt_reset_thetadot,
        tilt_reset_phidot=args.tilt_reset_phidot,
        swing_energy_coef=args.swing_energy_coef,
        swing_energy_floor_coef=args.swing_energy_floor_coef,
        swing_energy_delta_coef=args.swing_energy_delta_coef,
        swing_energy_target=args.swing_energy_target,
        swing_energy_width=args.swing_energy_width,
        swing_energy_delta_scale=args.swing_energy_delta_scale,
        spin_soft_limit=args.spin_soft_limit,
        spin_penalty=args.spin_penalty,
        action_coef=args.action_coef,
        du_coef=args.du_coef,
        balance_angle=args.balance_angle,
        phase_blend_width=args.phase_blend_width,
        top_width=args.top_width,
        top_coef=args.top_coef,
        wide_top_width=args.wide_top_width,
        wide_top_coef=args.wide_top_coef,
        capture_theta_dot_width=args.capture_theta_dot_width,
        capture_phi_dot_width=args.capture_phi_dot_width,
        capture_coef=args.capture_coef,
        stable_coef=args.stable_coef,
        stable_theta_dot_width=args.stable_theta_dot_width,
        stable_phi_dot_width=args.stable_phi_dot_width,
        balance_reward_mode=args.balance_reward_mode,
        balance_alive_bonus=args.balance_alive_bonus,
        theta_err_coef=args.theta_err_coef,
        theta_dot_coef=args.theta_dot_coef,
        phi_dot_coef=args.phi_dot_coef,
        balance_energy_coef=args.balance_energy_coef,
        arm_angle_coef=args.arm_angle_coef,
        reward_clip=args.reward_clip,
        device=device,
    )


def resolve_path(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else HERE / p


def load_capture_state_file(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or "qpos" not in data or "qvel" not in data:
        raise RuntimeError(f"invalid capture-state file: {path}")
    return data["qpos"].to(device, dtype=torch.float32), data["qvel"].to(device, dtype=torch.float32)


def save_capture_state_file(path: Path, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
    torch.save({"qpos": qpos.detach().cpu(), "qvel": qvel.detach().cpu()}, path)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    wp.config.quiet = True
    wp.init()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MuJoCo Warp training")
    device = torch.device("cuda")
    eval_reset = args.reset_mode if args.eval_reset_mode == "same" else args.eval_reset_mode
    obs_dim = 7 if args.obs_prev_u else 6

    actor = Actor(obs_dim=obs_dim, hidden=args.hidden, torque_limit=args.torque_limit).to(device)
    critic = Critic(obs_dim=obs_dim, hidden=args.hidden, torque_limit=args.torque_limit).to(device)
    actor_targ = Actor(obs_dim=obs_dim, hidden=args.hidden, torque_limit=args.torque_limit).to(device)
    critic_targ = Critic(obs_dim=obs_dim, hidden=args.hidden, torque_limit=args.torque_limit).to(device)
    anchor_actor: Actor | None = None
    actor_targ.load_state_dict(actor.state_dict())
    critic_targ.load_state_dict(critic.state_dict())
    if args.load:
        ckpt = torch.load(resolve_path(args.load), map_location=device)
        if isinstance(ckpt, dict) and "actor" in ckpt:
            actor.load_state_dict(_migrate_actor_sd(ckpt["actor"], obs_dim))
            if "critic" in ckpt and not args.load_actor_only:
                critic.load_state_dict(ckpt["critic"])
                print(f"loaded actor+critic -> {resolve_path(args.load)}", flush=True)
            else:
                print(f"loaded actor only -> {resolve_path(args.load)}", flush=True)
        else:
            actor.load_state_dict(_migrate_actor_sd(ckpt, obs_dim))
            print(f"loaded actor only -> {resolve_path(args.load)}", flush=True)
        actor_targ.load_state_dict(actor.state_dict())
        critic_targ.load_state_dict(critic.state_dict())
        if args.actor_anchor_coef > 0.0:
            anchor_actor = Actor(obs_dim=obs_dim, hidden=args.hidden, torque_limit=args.torque_limit).to(device)
            anchor_actor.load_state_dict(actor.state_dict())
            anchor_actor.eval()
            for p_anchor in anchor_actor.parameters():
                p_anchor.requires_grad_(False)
    actor_opt = optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = optim.Adam(critic.parameters(), lr=args.critic_lr)
    replay = ReplayBuffer(args.replay_size, obs_dim, 1, device)

    train_env = make_env(args, args.num_worlds, args.seed, args.reset_mode, device)
    eval_env = make_env(args, args.eval_worlds, args.seed + 20_000, eval_reset, device)
    exact_eval_env = None
    exact_eval_steps = int(args.exact_eval_steps or args.eval_steps)
    if args.exact_eval_worlds > 0:
        exact_eval_env = make_env(args, args.exact_eval_worlds, args.seed + 30_000, "down_exact", device)

    capture_qpos = capture_qvel = None
    eval_capture_qpos = eval_capture_qvel = None
    if args.capture_states:
        capture_qpos, capture_qvel = load_capture_state_file(resolve_path(args.capture_states), device)
        print(f"capture states loaded -> {resolve_path(args.capture_states)} size={capture_qpos.shape[0]}", flush=True)
    if args.eval_capture_states:
        eval_capture_qpos, eval_capture_qvel = load_capture_state_file(resolve_path(args.eval_capture_states), device)
        print(
            f"eval capture states loaded -> {resolve_path(args.eval_capture_states)} size={eval_capture_qpos.shape[0]}",
            flush=True,
        )
    if args.capture_collect_steps > 0:
        collect_env = make_env(args, args.capture_collect_worlds, args.seed + 50_000, "down", device)
        actor.eval()
        capture_qpos, capture_qvel = collect_capture_states(
            collect_env,
            actor,
            args.capture_collect_steps,
            args.episode_steps,
            args.capture_theta_err,
            args.capture_energy_min,
            args.capture_energy_max,
            args.capture_max_states,
            args.capture_log_every,
        )
        print(f"capture states collected size={capture_qpos.shape[0]}", flush=True)
    if capture_qpos is not None and capture_qvel is not None:
        train_env.set_capture_states(capture_qpos, capture_qvel)
        if eval_reset == "capture":
            if eval_capture_qpos is not None and eval_capture_qvel is not None:
                eval_env.set_capture_states(eval_capture_qpos, eval_capture_qvel)
            else:
                eval_env.set_capture_states(capture_qpos, capture_qvel)
        if args.save_capture_states:
            save_capture_state_file(resolve_path(args.save_capture_states), capture_qpos, capture_qvel)
            print(f"capture states saved -> {resolve_path(args.save_capture_states)}", flush=True)

    print("=== Furuta TD3 Warp ===", flush=True)
    print(
        f"device={device} worlds={args.num_worlds} eval_worlds={args.eval_worlds} "
        f"collect_steps={args.collect_steps} grad_steps={args.gradient_steps} batch={args.batch_size}",
        flush=True,
    )
    print(
        f"reset={args.reset_mode} eval_reset={eval_reset} torque_limit=+/-{args.torque_limit} "
        f"gamma={args.gamma} tau={args.tau} policy_delay={args.policy_delay} actor_start_updates={args.actor_start_updates}",
        flush=True,
    )
    if exact_eval_env is not None:
        print(
            f"exact_eval=down_exact worlds={args.exact_eval_worlds} steps={exact_eval_steps} "
            f"hold_delta={args.exact_hold_best_delta} after_delta={args.exact_after_best_delta} "
            f"mean_delta={args.exact_mean_hold_best_delta} score_delta={args.exact_score_best_delta} top_k={args.exact_top_k}",
            flush=True,
        )
    if args.cpu_eval_every > 0:
        print(
            f"cpu_eval=MuJoCo every={args.cpu_eval_every} steps={args.cpu_eval_steps} "
            f"rollouts={args.cpu_eval_rollouts} jitter={args.cpu_eval_jitter}",
            flush=True,
        )
    print(
        f"termination={args.termination_mode} penalty={args.termination_penalty} min_steps={args.terminate_min_steps} "
        f"safety(phid={args.terminate_phi_dot}, thetad={args.terminate_theta_dot}, E={args.terminate_energy}) "
        f"after_hit(theta_err={args.terminate_after_hit_theta_err}, thetad={args.terminate_after_hit_theta_dot})",
        flush=True,
    )
    print(
        f"reward=hybrid_energy_lqr Ecoef={args.swing_energy_coef} floor={args.swing_energy_floor_coef} "
        f"pump={args.swing_energy_delta_coef} spin_limit={args.spin_soft_limit} spin_pen={args.spin_penalty} "
        f"u_coef={args.action_coef} du_coef={args.du_coef}",
        flush=True,
    )
    print(
        f"post_hit_bonus stable={args.post_hit_stable_bonus} "
        f"cond(theta_err<{args.post_hit_stable_theta_err}, thetad<{args.post_hit_stable_theta_dot}, phid<{args.post_hit_stable_phi_dot})",
        flush=True,
    )
    print(
        f"balance_r2 top={args.top_coef}/{args.top_width} wide_top={args.wide_top_coef}/{args.wide_top_width} "
        f"capture={args.capture_coef} widths=({args.capture_theta_dot_width},{args.capture_phi_dot_width}) "
        f"stable={args.stable_coef} theta_dot={args.theta_dot_coef} phi_dot={args.phi_dot_coef} "
        f"Ebal={args.balance_energy_coef}",
        flush=True,
    )
    print(
        f"teacher steps={args.teacher_steps} mode={args.teacher_mode} k={args.teacher_k} kd={args.teacher_kd} "
        f"Etarget={args.teacher_energy_target}",
        flush=True,
    )

    if args.load_teacher_data:
        replay.load(resolve_path(args.load_teacher_data))
        print(f"teacher replay loaded -> {resolve_path(args.load_teacher_data)} size={replay.size}", flush=True)
    if args.teacher_steps > 0:
        seed_teacher_replay(train_env, replay, args.teacher_steps, args.episode_steps, args, args.teacher_log_every)
    if args.save_teacher_data:
        replay.save(resolve_path(args.save_teacher_data))
        print(f"teacher replay saved -> {resolve_path(args.save_teacher_data)} size={replay.size}", flush=True)
    if args.policy_warmup_steps > 0:
        print(
            f"=== policy warmup: steps={args.policy_warmup_steps} worlds={args.num_worlds} "
            f"noise={args.exploration_noise} ===",
            flush=True,
        )
        actor.eval()
        warm_obs = train_env.reset()
        warm_clock = torch.zeros(args.num_worlds, device=device, dtype=torch.int32)
        warm_hit = torch.zeros(args.num_worlds, device=device, dtype=torch.bool)
        warm_stable_steps = torch.zeros(args.num_worlds, device=device, dtype=torch.float32)
        warm_total_env_steps = replay.size
        done_steps = 0
        while done_steps < args.policy_warmup_steps:
            chunk = min(args.policy_warmup_log_every, args.policy_warmup_steps - done_steps)
            warm_obs, warm_clock, warm_hit, warm_stable_steps, warm_metrics = collect_policy_steps(
                train_env,
                actor,
                replay,
                warm_obs,
                warm_clock,
                warm_hit,
                warm_stable_steps,
                args,
                chunk,
                warm_total_env_steps,
            )
            done_steps += chunk
            warm_total_env_steps += chunk * args.num_worlds
            print(
                f"policy warmup {done_steps:>5d}/{args.policy_warmup_steps} | buffer={replay.size} | "
                f"up={warm_metrics.get('upright', 0.0):.3f} E={warm_metrics.get('energy_norm', 0.0):.3f} "
                f"top={warm_metrics.get('top_shape', 0.0):.3f} stable={warm_metrics.get('stable_shape', 0.0):.3f} "
                f"|phid|={warm_metrics.get('phi_dot_abs', 0.0):.3f} |u|={warm_metrics.get('u_abs', 0.0):.3f} "
                f"done={warm_metrics.get('done_frac', 0.0):.3f} term={warm_metrics.get('term_frac', 0.0):.3f}",
                flush=True,
            )
    if args.updates == 0:
        return
    if replay.size < args.batch_size:
        raise RuntimeError("replay buffer is smaller than batch size; increase --teacher-steps or lower --batch-size")

    obs = train_env.reset()
    episode_clock = torch.zeros(args.num_worlds, device=device, dtype=torch.int32)
    episode_hit = torch.zeros(args.num_worlds, device=device, dtype=torch.bool)
    episode_stable_steps = torch.zeros(args.num_worlds, device=device, dtype=torch.float32)
    total_env_steps = replay.size
    total_updates = 0
    best_score = -float("inf")
    best_stable_score = -float("inf")
    best_hold_steps = -float("inf")
    best_mean_hold_steps = -float("inf")
    best_exact_hold_steps = -float("inf")
    best_exact_after = -float("inf")
    best_exact_mean_hold_steps = -float("inf")
    best_exact_score = -float("inf")
    best_cpu_hold_steps = -float("inf")
    best_cpu_score = -float("inf")
    best_cpu_robust_score = -float("inf")
    best_update = 0
    best_stable_update = 0
    best_hold_update = 0
    best_mean_hold_update = 0
    best_exact_hold_update = 0
    best_exact_after_update = 0
    best_exact_mean_hold_update = 0
    best_exact_score_update = 0
    best_cpu_hold_update = 0
    best_cpu_score_update = 0
    best_cpu_robust_update = 0
    exact_top_candidates: list[tuple[float, int, Path]] = []
    last_improvement_update = 0
    best_path = HERE / f"{args.out_prefix}_best.pt"
    stable_best_path = HERE / f"{args.out_prefix}_stable_best.pt"
    hold_best_path = HERE / f"{args.out_prefix}_hold_best.pt"
    mean_hold_best_path = HERE / f"{args.out_prefix}_mean_hold_best.pt"
    exact_hold_best_path = HERE / f"{args.out_prefix}_exact_hold_best.pt"
    exact_after_best_path = HERE / f"{args.out_prefix}_exact_after_best.pt"
    exact_mean_hold_best_path = HERE / f"{args.out_prefix}_exact_mean_hold_best.pt"
    exact_score_best_path = HERE / f"{args.out_prefix}_exact_score_best.pt"
    cpu_hold_best_path = HERE / f"{args.out_prefix}_cpu_hold_best.pt"
    cpu_score_best_path = HERE / f"{args.out_prefix}_cpu_score_best.pt"
    cpu_robust_best_path = HERE / f"{args.out_prefix}_cpu_robust_best.pt"
    t_start = time.time()

    actor.eval()
    init_metrics = evaluate(eval_env, actor, args.eval_steps)
    best_score, best_stable_score = score_metrics(init_metrics)
    best_hold_steps = init_metrics.get("max_hold_steps", 0.0)
    best_mean_hold_steps = init_metrics.get("mean_hold_steps", 0.0)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, best_path)
    export_actor(actor, HERE / f"{args.out_prefix}_best.script.pt", device)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, stable_best_path)
    export_actor(actor, HERE / f"{args.out_prefix}_stable_best.script.pt", device)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, hold_best_path)
    export_actor(actor, HERE / f"{args.out_prefix}_hold_best.script.pt", device)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, mean_hold_best_path)
    export_actor(actor, HERE / f"{args.out_prefix}_mean_hold_best.script.pt", device)
    init_exact_metrics = None
    if exact_eval_env is not None:
        init_exact_metrics = evaluate(exact_eval_env, actor, exact_eval_steps)
        best_exact_hold_steps = init_exact_metrics.get("max_hold_steps", 0.0)
        best_exact_after = init_exact_metrics.get("stable_after_hit", 0.0)
        best_exact_mean_hold_steps = init_exact_metrics.get("mean_hold_steps", 0.0)
        best_exact_score = exact_score_metrics(init_exact_metrics)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_hold_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_exact_hold_best.script.pt", device)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_after_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_exact_after_best.script.pt", device)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_mean_hold_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_exact_mean_hold_best.script.pt", device)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_score_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_exact_score_best.script.pt", device)
    print(
        f"initial eval | ret={init_metrics['return']:>8.1f} | "
        f"last_up={init_metrics['last_upright']:.3f} last_top={init_metrics['last_top']:.3f} "
        f"stable={init_metrics['stable_last']:.3f} strict={init_metrics.get('strict_stable_last', 0.0):.3f} after={init_metrics.get('stable_after_hit', 0.0):.3f} hold={init_metrics.get('max_hold_steps', 0.0):.0f} meanhold={init_metrics.get('mean_hold_steps', 0.0):.0f} h10={init_metrics.get('hold_10s_frac', 0.0):.2f} h20={init_metrics.get('hold_20s_frac', 0.0):.2f} hit={init_metrics['hit_frac']:.2f} "
        f"|phid|={init_metrics['phi_dot']:.3f} |du|={init_metrics['du']:.3f} | "
        f"score={best_score:>8.2f} stable_score={best_stable_score:>8.2f}",
        flush=True,
    )
    if init_exact_metrics is not None:
        print(
            f"initial exact | after={init_exact_metrics.get('stable_after_hit', 0.0):.3f} "
            f"hold={init_exact_metrics.get('max_hold_steps', 0.0):.0f} "
            f"meanhold={init_exact_metrics.get('mean_hold_steps', 0.0):.0f} "
            f"h10={init_exact_metrics.get('hold_10s_frac', 0.0):.2f} h20={init_exact_metrics.get('hold_20s_frac', 0.0):.2f} "
            f"first={init_exact_metrics.get('first_hit', 0.0):.0f} "
            f"last_up={init_exact_metrics.get('last_upright', 0.0):.3f} strict={init_exact_metrics.get('strict_stable_last', 0.0):.3f} "
            f"exact_score={best_exact_score:.1f}",
            flush=True,
        )
    if args.cpu_eval_every > 0:
        init_cpu_metrics = cpu_mujoco_evaluate(actor, args, args.cpu_eval_steps, args.cpu_eval_rollouts, args.cpu_eval_jitter, args.seed + 40_000)
        best_cpu_hold_steps = init_cpu_metrics.get("max_hold_steps", 0.0)
        best_cpu_score = cpu_score_metrics(init_cpu_metrics)
        best_cpu_robust_score = cpu_robust_score_metrics(init_cpu_metrics)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, cpu_hold_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_cpu_hold_best.script.pt", device)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, cpu_score_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_cpu_score_best.script.pt", device)
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, cpu_robust_best_path)
        export_actor(actor, HERE / f"{args.out_prefix}_cpu_robust_best.script.pt", device)
        print(
            f"initial cpu | after={init_cpu_metrics.get('stable_after_hit', 0.0):.3f} "
            f"hold={init_cpu_metrics.get('max_hold_steps', 0.0):.0f} bestroll={init_cpu_metrics.get('best_rollout_hold_steps', 0.0):.0f} "
            f"med={init_cpu_metrics.get('median_hold_steps', 0.0):.0f} p25={init_cpu_metrics.get('p25_hold_steps', 0.0):.0f} "
            f"meanhold={init_cpu_metrics.get('mean_hold_steps', 0.0):.0f} "
            f"h5={init_cpu_metrics.get('hold_5s_frac', 0.0):.2f} h10={init_cpu_metrics.get('hold_10s_frac', 0.0):.2f} h20={init_cpu_metrics.get('hold_20s_frac', 0.0):.2f} "
            f"final_stable={init_cpu_metrics.get('final_stable_frac', 0.0):.2f} "
            f"score={best_cpu_score:.1f} robust={best_cpu_robust_score:.1f}",
            flush=True,
        )

    for update in range(1, args.updates + 1):
        t0 = time.time()
        actor.eval()
        obs, episode_clock, episode_hit, episode_stable_steps, collect_metrics = collect_policy_steps(
            train_env, actor, replay, obs, episode_clock, episode_hit, episode_stable_steps, args, args.collect_steps, total_env_steps
        )
        total_env_steps += args.collect_steps * args.num_worlds
        actor.train()
        losses = {"critic": 0.0, "actor": 0.0, "q1": 0.0, "target_q": 0.0}
        for _ in range(args.gradient_steps):
            total_updates += 1
            out = td3_update(
                actor, critic, actor_targ, critic_targ, actor_opt, critic_opt, replay, args, total_updates, anchor_actor
            )
            for k, v in out.items():
                losses[k] += v / args.gradient_steps
        wp.synchronize()
        dt = time.time() - t0

        if update == 1 or update % args.eval_every == 0:
            actor.eval()
            metrics = evaluate(eval_env, actor, args.eval_steps)
            score, stable_score = score_metrics(metrics)
            exact_metrics = evaluate(exact_eval_env, actor, exact_eval_steps) if exact_eval_env is not None else None
            elapsed = time.time() - t_start
            print(
                f"upd {update:>4d}/{args.updates} | buf={replay.size:>7d} | "
                f"closs={losses['critic']:>8.3f} | aloss={losses['actor']:>8.3f} | "
                f"q={losses['q1']:>7.2f}/{losses['target_q']:>7.2f} | "
                f"ret={metrics['return']:>8.1f} | up={metrics['upright']:.3f} last_up={metrics['last_upright']:.3f} | "
                f"E={metrics['energy']:.3f} last_E={metrics['last_energy']:.3f} Etgt={metrics['target_energy']:.3f} | "
                f"top={metrics['top']:.3f} last_top={metrics['last_top']:.3f} wide={metrics['last_wide_top']:.3f} cap={metrics['last_capture']:.3f} "
                f"stable={metrics['stable_last']:.3f} strict={metrics.get('strict_stable_last', 0.0):.3f} after={metrics.get('stable_after_hit', 0.0):.3f} hold={metrics.get('max_hold_steps', 0.0):.0f} meanhold={metrics.get('mean_hold_steps', 0.0):.0f} h10={metrics.get('hold_10s_frac', 0.0):.2f} h20={metrics.get('hold_20s_frac', 0.0):.2f} hit={metrics['hit_frac']:.2f} first={metrics['first_hit']:.0f} | "
                f"err={metrics['theta_err']:.3f} last_err={metrics['last_theta_err']:.3f} arm={metrics['arm_err']:.3f} | "
                f"|phid|={metrics['phi_dot']:.3f} |thetad|={metrics['theta_dot']:.3f} spin={metrics['spin']:.3f} | "
                f"|u|={metrics['u']:.3f} |du|={metrics['du']:.3f} posthit={collect_metrics.get('post_hit_stable_frac', 0.0):.3f} streak_s={collect_metrics.get('stable_streak_s', 0.0):.2f} train_done={collect_metrics.get('done_frac', 0.0):.3f}/{collect_metrics.get('term_frac', 0.0):.3f} | "
                f"score={score:>8.2f} stable_score={stable_score:>8.2f} | "
                f"{dt:5.2f}s/upd elapsed={elapsed/60:.1f}m",
                flush=True,
            )
            if exact_metrics is not None:
                exact_score = exact_score_metrics(exact_metrics)
                print(
                    f"  exact_down | after={exact_metrics.get('stable_after_hit', 0.0):.3f} "
                    f"hold={exact_metrics.get('max_hold_steps', 0.0):.0f} "
                    f"meanhold={exact_metrics.get('mean_hold_steps', 0.0):.0f} "
                    f"h10={exact_metrics.get('hold_10s_frac', 0.0):.2f} h20={exact_metrics.get('hold_20s_frac', 0.0):.2f} "
                    f"first={exact_metrics.get('first_hit', 0.0):.0f} "
                    f"last_up={exact_metrics.get('last_upright', 0.0):.3f} strict={exact_metrics.get('strict_stable_last', 0.0):.3f} "
                    f"exact_score={exact_score:.1f} | "
                    f"best_exact hold={best_exact_hold_steps:.0f}@{best_exact_hold_update} "
                    f"after={best_exact_after:.3f}@{best_exact_after_update} "
                    f"mean={best_exact_mean_hold_steps:.0f}@{best_exact_mean_hold_update} "
                    f"score={best_exact_score:.1f}@{best_exact_score_update}",
                    flush=True,
                )
            else:
                exact_score = -float("inf")
            hold_steps = metrics.get("max_hold_steps", 0.0)
            mean_hold_steps = metrics.get("mean_hold_steps", 0.0)
            exact_hold_steps = exact_metrics.get("max_hold_steps", 0.0) if exact_metrics is not None else -float("inf")
            exact_after = exact_metrics.get("stable_after_hit", 0.0) if exact_metrics is not None else -float("inf")
            exact_mean_hold_steps = exact_metrics.get("mean_hold_steps", 0.0) if exact_metrics is not None else -float("inf")
            if score > best_score + args.early_stop_delta:
                best_score = score
                best_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_best.script.pt", device)
                print(f"  best -> {best_path}", flush=True)
            if stable_score > best_stable_score + args.early_stop_delta:
                best_stable_score = stable_score
                best_stable_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, stable_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_stable_best.script.pt", device)
                print(f"  stable_best -> {stable_best_path}", flush=True)
            if hold_steps > best_hold_steps + args.hold_best_delta:
                best_hold_steps = hold_steps
                best_hold_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, hold_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_hold_best.script.pt", device)
                print(f"  hold_best -> {hold_best_path}", flush=True)
            if mean_hold_steps > best_mean_hold_steps + args.mean_hold_best_delta:
                best_mean_hold_steps = mean_hold_steps
                best_mean_hold_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, mean_hold_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_mean_hold_best.script.pt", device)
                print(f"  mean_hold_best -> {mean_hold_best_path}", flush=True)
            if exact_metrics is not None and exact_hold_steps > best_exact_hold_steps + args.exact_hold_best_delta:
                best_exact_hold_steps = exact_hold_steps
                best_exact_hold_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_hold_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_exact_hold_best.script.pt", device)
                print(f"  exact_hold_best -> {exact_hold_best_path}", flush=True)
            if exact_metrics is not None and exact_after > best_exact_after + args.exact_after_best_delta:
                best_exact_after = exact_after
                best_exact_after_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_after_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_exact_after_best.script.pt", device)
                print(f"  exact_after_best -> {exact_after_best_path}", flush=True)
            if exact_metrics is not None and exact_mean_hold_steps > best_exact_mean_hold_steps + args.exact_mean_hold_best_delta:
                best_exact_mean_hold_steps = exact_mean_hold_steps
                best_exact_mean_hold_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_mean_hold_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_exact_mean_hold_best.script.pt", device)
                print(f"  exact_mean_hold_best -> {exact_mean_hold_best_path}", flush=True)
            if exact_metrics is not None and exact_score > best_exact_score + args.exact_score_best_delta:
                best_exact_score = exact_score
                best_exact_score_update = update
                last_improvement_update = update
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, exact_score_best_path)
                export_actor(actor, HERE / f"{args.out_prefix}_exact_score_best.script.pt", device)
                print(f"  exact_score_best -> {exact_score_best_path}", flush=True)
            if exact_metrics is not None and args.exact_top_k > 0:
                top_cutoff = min((item[0] for item in exact_top_candidates), default=-float("inf"))
                if len(exact_top_candidates) < args.exact_top_k or exact_score > top_cutoff:
                    candidate_path = HERE / (
                        f"{args.out_prefix}_exact_candidate_u{update:04d}_s{exact_score:.0f}"
                        f"_h{exact_hold_steps:.0f}_m{exact_mean_hold_steps:.0f}_a{exact_after:.3f}.pt"
                    )
                    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, candidate_path)
                    export_actor(actor, candidate_path.with_suffix(".script.pt"), device)
                    exact_top_candidates.append((exact_score, update, candidate_path))
                    exact_top_candidates.sort(key=lambda item: item[0], reverse=True)
                    exact_top_candidates = exact_top_candidates[: args.exact_top_k]
                    ranks = ", ".join(f"u{u}:s{s:.0f}" for s, u, _ in exact_top_candidates)
                    print(f"  exact_top_candidate -> {candidate_path} | top{args.exact_top_k}: {ranks}", flush=True)
            if args.cpu_eval_every > 0 and (update == 1 or update % args.cpu_eval_every == 0):
                cpu_metrics = cpu_mujoco_evaluate(
                    actor,
                    args,
                    args.cpu_eval_steps,
                    args.cpu_eval_rollouts,
                    args.cpu_eval_jitter,
                    args.seed + 40_000 + update,
                )
                cpu_score = cpu_score_metrics(cpu_metrics)
                cpu_robust_score = cpu_robust_score_metrics(cpu_metrics)
                cpu_hold_steps = cpu_metrics.get("max_hold_steps", 0.0)
                print(
                    f"  cpu_mj | after={cpu_metrics.get('stable_after_hit', 0.0):.3f} "
                    f"hold={cpu_hold_steps:.0f} bestroll={cpu_metrics.get('best_rollout_hold_steps', 0.0):.0f} "
                    f"med={cpu_metrics.get('median_hold_steps', 0.0):.0f} p25={cpu_metrics.get('p25_hold_steps', 0.0):.0f} "
                    f"meanhold={cpu_metrics.get('mean_hold_steps', 0.0):.0f} "
                    f"h5={cpu_metrics.get('hold_5s_frac', 0.0):.2f} h10={cpu_metrics.get('hold_10s_frac', 0.0):.2f} h20={cpu_metrics.get('hold_20s_frac', 0.0):.2f} "
                    f"first={cpu_metrics.get('first_hit', 0.0):.0f} final_stable={cpu_metrics.get('final_stable_frac', 0.0):.2f} "
                    f"final_err={cpu_metrics.get('final_theta_err', 0.0):.3f} "
                    f"score={cpu_score:.1f} robust={cpu_robust_score:.1f} | "
                    f"best_cpu hold={best_cpu_hold_steps:.0f}@{best_cpu_hold_update} "
                    f"score={best_cpu_score:.1f}@{best_cpu_score_update} robust={best_cpu_robust_score:.1f}@{best_cpu_robust_update}",
                    flush=True,
                )
                if cpu_hold_steps > best_cpu_hold_steps + args.cpu_hold_best_delta:
                    best_cpu_hold_steps = cpu_hold_steps
                    best_cpu_hold_update = update
                    last_improvement_update = update
                    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, cpu_hold_best_path)
                    export_actor(actor, HERE / f"{args.out_prefix}_cpu_hold_best.script.pt", device)
                    print(f"  cpu_hold_best -> {cpu_hold_best_path}", flush=True)
                if cpu_score > best_cpu_score + args.cpu_score_best_delta:
                    best_cpu_score = cpu_score
                    best_cpu_score_update = update
                    last_improvement_update = update
                    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, cpu_score_best_path)
                    export_actor(actor, HERE / f"{args.out_prefix}_cpu_score_best.script.pt", device)
                    print(f"  cpu_score_best -> {cpu_score_best_path}", flush=True)
                if cpu_robust_score > best_cpu_robust_score + args.cpu_robust_best_delta:
                    best_cpu_robust_score = cpu_robust_score
                    best_cpu_robust_update = update
                    last_improvement_update = update
                    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, cpu_robust_best_path)
                    export_actor(actor, HERE / f"{args.out_prefix}_cpu_robust_best.script.pt", device)
                    print(f"  cpu_robust_best -> {cpu_robust_best_path}", flush=True)
            if (
                args.early_stop_patience > 0
                and update >= args.early_stop_min_updates
                and update - last_improvement_update >= args.early_stop_patience
            ):
                print(
                    f"early stop: no score/stable_score/hold/mean_hold/exact improvement for {update - last_improvement_update} eval updates "
                    f"(best upd {best_update}, score {best_score:.2f}; "
                    f"stable_best upd {best_stable_update}, stable_score {best_stable_score:.2f}; "
                    f"hold_best upd {best_hold_update}, hold {best_hold_steps:.0f}; "
                    f"mean_hold_best upd {best_mean_hold_update}, mean_hold {best_mean_hold_steps:.0f}; "
                    f"exact_hold_best upd {best_exact_hold_update}, exact_hold {best_exact_hold_steps:.0f}; "
                    f"exact_after_best upd {best_exact_after_update}, exact_after {best_exact_after:.3f}; "
                    f"exact_mean_hold_best upd {best_exact_mean_hold_update}, exact_mean_hold {best_exact_mean_hold_steps:.0f}; "
                    f"exact_score_best upd {best_exact_score_update}, exact_score {best_exact_score:.1f}; "
                    f"cpu_hold_best upd {best_cpu_hold_update}, cpu_hold {best_cpu_hold_steps:.0f}; "
                    f"cpu_score_best upd {best_cpu_score_update}, cpu_score {best_cpu_score:.1f}; "
                    f"cpu_robust_best upd {best_cpu_robust_update}, cpu_robust {best_cpu_robust_score:.1f})",
                    flush=True,
                )
                break
        else:
            print(
                f"upd {update:>4d}/{args.updates} | buf={replay.size:>7d} | "
                f"closs={losses['critic']:>8.3f} | aloss={losses['actor']:>8.3f} | "
                f"collect_up={collect_metrics.get('upright', 0.0):.3f} E={collect_metrics.get('energy_norm', 0.0):.3f} "
                f"|phid|={collect_metrics.get('phi_dot_abs', 0.0):.3f} |u|={collect_metrics.get('u_abs', 0.0):.3f} "
                f"posthit={collect_metrics.get('post_hit_stable_frac', 0.0):.3f} streak_s={collect_metrics.get('stable_streak_s', 0.0):.2f} done={collect_metrics.get('done_frac', 0.0):.3f} term={collect_metrics.get('term_frac', 0.0):.3f} | {dt:5.2f}s/upd",
                flush=True,
            )

    final_path = HERE / f"{args.out_prefix}.pt"
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, final_path)
    export_actor(actor, HERE / f"{args.out_prefix}.script.pt", device)
    print(f"weights -> {final_path}", flush=True)
    print(f"best    -> {best_path} (score {best_score:.2f})", flush=True)
    print(f"stable  -> {stable_best_path} (stable_score {best_stable_score:.2f})", flush=True)
    print(f"hold    -> {hold_best_path} (hold {best_hold_steps:.0f})", flush=True)
    print(f"meanhold -> {mean_hold_best_path} (mean_hold {best_mean_hold_steps:.0f})", flush=True)
    if exact_eval_env is not None:
        print(f"exact_hold -> {exact_hold_best_path} (exact_hold {best_exact_hold_steps:.0f})", flush=True)
        print(f"exact_after -> {exact_after_best_path} (exact_after {best_exact_after:.3f})", flush=True)
        print(f"exact_meanhold -> {exact_mean_hold_best_path} (exact_mean_hold {best_exact_mean_hold_steps:.0f})", flush=True)
        print(f"exact_score -> {exact_score_best_path} (exact_score {best_exact_score:.1f})", flush=True)
        if exact_top_candidates:
            ranks = ", ".join(f"u{u}:s{s:.0f}:{p.name}" for s, u, p in exact_top_candidates)
            print(f"exact_top_candidates -> {ranks}", flush=True)
    if args.cpu_eval_every > 0:
        print(f"cpu_hold -> {cpu_hold_best_path} (cpu_hold {best_cpu_hold_steps:.0f})", flush=True)
        print(f"cpu_score -> {cpu_score_best_path} (cpu_score {best_cpu_score:.1f})", flush=True)
        print(f"cpu_robust -> {cpu_robust_best_path} (cpu_robust {best_cpu_robust_score:.1f})", flush=True)


if __name__ == "__main__":
    main()
