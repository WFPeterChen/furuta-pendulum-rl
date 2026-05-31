# 02 — 理论：动力学、观测、奖励、极限环

## 1. 系统与坐标（见 `src/furuta_pendulum.xml`）

旋转倒立摆（Furuta / rotary inverted pendulum），欠驱动：1 个电机、2 个自由度。

- `qpos[0] = phi`：**旋臂**角，绕世界 z 轴，**被驱动**（电机力矩，`ctrlrange ±3 N·m`）。
- `qpos[1] = theta`：**摆杆**铰链角，**被动**；轴沿旋臂 x 轴。`theta=0` 下垂，`theta=π` 竖直向上。
- 积分器 RK4，`timestep=0.01`（100 Hz 控制）。
- 旋臂长 0.32 m，摆杆长 0.36 m（杆尖有 site `pendulum_tip`，扰动测试用它定位力作用点）。

欠驱动的本质难点：要让摆杆停在竖直不动点，只能通过**旋臂运动**间接控制摆杆——任何摆杆扰动都需要旋臂加速度去纠正。一个"好"的镇定器会把旋臂速度也阻尼到≈0；一个"差"的会陷入**旋臂持续小幅来回摆动的极限环**（见 §5）。

## 2. 观测（7 维）与动作

```
obs = [cos φ, sin φ, cos θ, sin θ, φ̇/8, θ̇/12, prev_u/τ_lim]
action = u ∈ [-3, 3] N·m   (网络输出 τ_lim · tanh(·))
```

- 角度用 `cos/sin` 而非裸角，避免 ±π 跳变。
- 角速度归一化(/8, /12)到 O(1)，利于网络。
- **`prev_u`（上一时刻动作 / 力矩上限）是 v0.1 新增的第 7 维**。理由见 §6：没有它，`du`(动作变化)惩罚是隐藏历史项、不满足 Markov，策略也难以产生"带阻尼、平滑收敛到零"的控制。

## 3. 两阶段奖励：相位混合

```
balance_gate = sigmoid((balance_angle - theta_err) / phase_blend_width)   # 越接近竖直越接近1
swing_gate   = 1 - balance_gate
reward = swing_gate · r_swing + balance_gate · r_balance
```
v0.1：`balance_angle=0.58 rad`，`phase_blend_width=0.10`。即 `theta_err < ~0.58` 时逐渐切到立摆奖励。分阶段奖励是主流做法（起摆和镇定是不同的控制目标）。

## 4. 起摆：能量塑形（Åström 方法）

`r_swing` 核心是把摆杆**机械能**推向竖直点势能（`E_norm→1`）：
```
r_swing = 8.0·target_energy + 1.5·energy_floor + 3.0·energy_pump
          - 0.40·spin_excess² - action/du 惩罚
```
- `target_energy = exp(-((E_norm-1)/0.35)²)`：能量越接近顶点势能越好。
- `energy_pump = tanh(relu(ΔE)/...)`：奖励"正在往上泵能量"。
- `spin_excess`：旋臂转速超过软上限(3.1)就惩罚，防止疯转刷能量。

能量法是欠驱动起摆的经典稳健做法（力矩受限时尤其有效）。

## 5. 立摆：LQR 式二次代价（v0.1 的关键改动）

```
r_balance(lqr) = alive_bonus
               - q_θ·theta_err²      (15.0)
               - q_θ̇·theta_dot²       (0.30)
               - q_φ̇·phi_dot²         (0.40)   ← 旋臂速度,极限环的主控量
               - q_E·(E_norm-1)²      (4.0)
               - q_φ·arm_err²         (0.02)
               - r_u·u_norm²          (0.01)
               - r_du·du_norm²        (0.05)
alive_bonus = 10.0,  reward clamp [-30, 15]
```

**为什么是二次代价而不是高斯塑形——这是 v0.1 的理论核心：**

旧版(v0 / R34)用**高斯型**塑形奖励，如 `stable = exp(-(θ̇/w)²)·exp(-(φ̇/w)²)`。高斯函数在**峰顶导数为 0**：一旦旋臂速度 `φ̇` 进入 ~w 量级，再往 0 压**几乎不增加奖励**。于是策略没有动力把 `φ̇` 彻底归零，停在"高斯平顶"上来回晃 → **极限环**。

**LQR 式二次代价 `-q·φ̇²` 处处有非零梯度** `-2q·φ̇`，无论多接近 0 都在把速度往 0 拉。配合一个**常数 alive bonus**（"活着/立着就给固定奖励"，让长期立稳通过折扣累积自然被偏好），策略被结构性地推向**真正的不动点**而非周期轨道。

这就是为什么仅靠调高斯版的 `phi_dot` 惩罚权重（R36 把它从 0.5 加到 1.0）破不了环，而换成二次井奖励 + 从零训练一举解决（诊断里 `leave_reason` 的 `phi_dot` 占比从 72% 降到 0，capture 后只进稳定带一次再不出来）。

## 6. prev_u 与 Markov 性

`du`(动作变化率)惩罚和"带阻尼的平滑控制"都依赖"上一步动作"这一信息。若观测里没有 `prev_u`：
- `du` 惩罚使同一物理状态在不同历史下回报不同 → 破坏 Markov，critic 难学。
- 策略无法显式知道自己刚才出了多大力，难以产生导数阻尼式控制，容易形成由 1 步控制延迟驱动的极限环。

把 `prev_u` 放进观测后，这些都变成可学且 Markov 的。注意：单帧 `prev_u` 是最小补丁；更强的做法是**循环网络(LSTM/GRU)或多帧堆叠**(留给后续版本评估)。

## 7. 非终止长 episode

`--termination-mode none`，episode 跑满 6000 步(60s)不提前终止。"立得越久越好"完全靠**折扣回报累积 alive bonus**自然形成（gamma=0.995，有效视野 ~200 步）。这是 combined swing-up+balance 的主流设定——立起来后不终止，逼策略学会"长期保持"，掉下去也只是损失后续 alive 再重新起摆。

## 8. 算法：vanilla TD3

当 `actor-bc-coef=0` 且 `actor-anchor-coef=0` 时，actor 损失退化为标准 TD3 的 `-Q.mean()`。v0.1 从零训练就用这个纯 TD3，配正常学习率与大探索（见 `04` 不需要、参数见 `run_scratch_lqr_prevu.sh`）：
`actor-lr 1e-4 / critic-lr 3e-4 / policy-delay 2 / gamma 0.995 / tau 0.005 / batch 4096 / hidden 256 / exploration-noise 0.1 / policy-noise 0.2 / noise-clip 0.5 / random-steps 200000`。

> 关于"换 SAC/PPO 有没有用"：分析与小结见 `03_lessons_learned.md` §换算法。结论是**优化器不是瓶颈**，盆地 + 奖励结构才是；TD3 + LQR 奖励 + 从零已足够，且 TD3 单策略已有 sim2real 实证（见 `04`）。
