# 04 — 参考文献

调研主流旋转倒立摆 RL 奖励/方法时用到的来源，以及 v0.1 设计所依据的经典文献。

## 旋转倒立摆 RL（直接相关）

- **Ho & Nguyen, 2025 — Model-Free Swing-Up and Balance Control of a Rotary Inverted Pendulum using the TD3 Algorithm: Simulation and Experiments.** ETASR.
  <https://etasr.com/index.php/ETASR/article/view/9335>
  *用单个 TD3 同时完成起摆+立摆，且迁移到实机模型成功。奖励为 baseline − 二次代价（旋臂位置、摆杆偏离竖直、两角速度、Δu）。是"单策略 + TD3 + LQR 式奖励 + sim2real"的直接实证。*

- **Sim-to-Real RL for a Rotary Double-Inverted Pendulum (MDPI Mathematics, 2025).**
  <https://www.mdpi.com/2227-7390/13/12/1996>
  *指出朴素 DRL 起摆控制器因传感器噪声/系统延迟难迁移实机；TD3 在受限条件下成功镇定实机单摆。强调分阶段奖励、sim2real 差距来源。*

- **macstepien — Furuta pendulum simulation（SAC，全控制问题）.**
  <https://macstepien.github.io/blog/furuta-pendulum-simulation>
  *对比 A2C/DDPG/PPO/SAC/TD3，仅 SAC（网络放大到 512×3）稳定解出完整起摆+立摆；combined 任务 episode 不在立起时终止、跑满长度。*

- **energy-in-joles — Inverted-Pendulum-Robot（实机 SAC vs PPO）.**
  <https://github.com/energy-in-joles/Inverted-Pendulum-Robot>
  *实机项目；SAC 比 PPO 样本效率高、更早见效；reward 权重 / episode 长度 / 探索(gSDE) 是关键调参维度。*

- **EBERL — Energy-based Exploration for RL（QUBE2 Furuta 实机验证）.**
  *用能量模型(DeLaN)做目标导向探索，解力矩受限下传统 RL 解不了的起摆；在 Cartpole/Furuta/Pendubot 仿真 + Quanser QUBE2 实机验证。支撑"能量法起摆"的稳健性。*

- **Acrobot/Pendubot swing-up & balance with SAC (arXiv 2312.11311).**
  <https://arxiv.org/pdf/2312.11311>
  *相邻欠驱动系统的 SAC 起摆+镇定，说明 SAC 适合连续控制的理由。*

## 经典控制 / RL 基础（v0.1 设计依据）

- **Åström & Furuta, 2000 — "Swinging up a pendulum by energy control."** Automatica 36(2).
  *能量塑形起摆的奠基工作；本项目 `r_swing` 即此思路（把机械能推向顶点势能）。*

- **Gymnasium Pendulum-v1** — 经典连续控制基线奖励 `-(θ_err² + 0.1·θ̇² + 0.001·u²)`。
  <https://gymnasium.farama.org/environments/classic_control/pendulum/>
  *纯二次(LQR 式)代价 + 定长不终止；v0.1 立摆奖励的直接来源形状。*

- **Gymnasium MuJoCo Inverted(Double)Pendulum** — "healthy/alive reward" + 倒下终止 的范式。
  <https://gymnasium.farama.org/environments/mujoco/inverted_double_pendulum/>
  *v0.1 立摆的 `alive_bonus` 借鉴此处"活着就给奖、长期累积"的思想。*

- **Fujimoto et al., 2018 — Addressing Function Approximation Error in Actor-Critic Methods (TD3).** ICML.
  <https://arxiv.org/abs/1802.09477>
  *本项目算法。clipped double-Q、目标策略平滑、延迟策略更新。*

- **Haarnoja et al., 2018 — Soft Actor-Critic (SAC).**
  <https://arxiv.org/abs/1801.01290>
  *最大熵 RL；多个 Furuta 项目首选。注意：其熵项鼓励动作方差，对"收敛到静止不动点"不一定有利（见 03 的换算法分析）。*

- **Ng, Harada & Russell, 1999 — Policy invariance under reward transformations: theory and application to reward shaping.** ICML.
  <https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf>
  *potential-based reward shaping 的策略不变性保证；提醒"不当塑形会改变最优策略"——v0.1 放弃高额高斯塑形、回归 LQR 二次代价的理论依据之一。*

> 说明：上述链接中 `github.io` / 部分站点在本机网络下偶有访问限制；正文中的奖励形状与结论以可访问来源(ETASR/MDPI/Gymnasium/arXiv)与经典文献为准，github 项目作为工程实践佐证。
