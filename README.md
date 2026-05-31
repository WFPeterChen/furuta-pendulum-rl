# Furuta 旋转倒立摆 RL — v0.1（仿真 baseline，从零训练）

单一策略(single policy)在 MuJoCo 仿真中**从零**学会旋转倒立摆的**起摆 + 立摆**，并在标称模型下达到近乎完美的鲁棒立稳。本目录是 v0.1 的完整冻结资料，作为下一版 **sim2real** 的起点。

## 一句话结果

从下垂开始，**1.3s 起摆**，随后**连续立稳 58.7/60s**；40 条带扰动 rollout **全部 58.7s（标准差仅 1.4 步）**，收尾 `theta_err≈0.01`；轻推(≤2 rad/s)纹丝不动，重击(测到 12 rad/s)被打飞也能 ~1–2s 自己爬起来。**核心难题——平衡时旋臂停不下来的"极限环"——被彻底解决**（详见 `docs/03_lessons_learned.md`）。

主节点 checkpoint：`checkpoints/r39_scratch_lqr_prevu_cpu_robust_best.pt`（部署用 TorchScript：同名 `.script.pt`）。

## 目录结构

```
furuta_v0.1/
├── README.md                  # 本文件
├── src/                       # 代码 + 模型（互相 import + XML 同目录定位，勿拆分）
│   ├── furuta_pendulum.xml            # MJCF 模型
│   ├── train_td3_one_policy_hold_posthit.py   # 主训练器（MuJoCo Warp / TD3）
│   ├── run_scratch_lqr_prevu.sh       # 从零训练配方（v0.1 的入口）
│   ├── eval_furuta_policy_robust.py   # 40-rollout CPU 鲁棒评测（验收指标）
│   ├── diag_furuta_capture.py         # 失败模式诊断（极限环/恢复行为）
│   ├── render_furuta_one_policy_video.py  # 60s 录像
│   └── push_test_furuta.py            # 扰动鲁棒性测试（力箭头视频 + 恢复包络 sweep）
├── checkpoints/               # v0.1 主节点（resume + 部署）
├── results/                   # 关键演示视频
└── docs/
    ├── 01_workflow.md          # 系统化工作流 / 方法论（如何训练→评测→诊断→修复）
    ├── 02_theory_and_reward.md # 理论：动力学、能量起摆、LQR 立摆、极限环、prev_u
    ├── 03_lessons_learned.md   # R26→R39 的实战经验：什么失败、为什么、怎么破
    ├── 04_references.md        # 参考文献（含链接）
    └── 05_sim2real_next.md     # v0.2 sim2real 计划（domain randomization 等）
```

## 环境

- Python venv：`/home/peter/dl_env/bin/python`
- 依赖：`torch`、`mujoco`、`mujoco_warp`(GPU 训练)、`numpy`、`imageio[ffmpeg]`
- 训练需要 CUDA GPU（MuJoCo Warp）；评测/渲染用 CPU MuJoCo（double 精度，更贴近实机链路）。

## 快速开始

所有命令在 `src/` 下运行（`PY` 为上面的 venv python）。

```bash
cd furuta_v0.1/src
PY=/home/peter/dl_env/bin/python

# 1) 从零训练（v0.1 配方；GPU；约 25 分钟到饱和早停）
./run_scratch_lqr_prevu.sh

# 2) 40-rollout 鲁棒验收（CPU；这是判定好坏的硬指标）
$PY eval_furuta_policy_robust.py --rollouts 40 --steps 6000 --jitter 0.02 \
    ../checkpoints/r39_scratch_lqr_prevu_cpu_robust_best.pt

# 3) 失败模式诊断（capture 后是否进出/极限环；力随倾斜的响应）
$PY diag_furuta_capture.py --rollouts 60 ../checkpoints/r39_scratch_lqr_prevu_cpu_robust_best.pt

# 4) 60s 起摆+立摆录像
$PY render_furuta_one_policy_video.py --policy ../checkpoints/r39_scratch_lqr_prevu_cpu_robust_best.pt --duration 60

# 5) 扰动鲁棒性：恢复包络 sweep + 力箭头视频
$PY push_test_furuta.py --sweep ../checkpoints/r39_scratch_lqr_prevu_cpu_robust_best.pt
$PY push_test_furuta.py ../checkpoints/r39_scratch_lqr_prevu_cpu_robust_best.pt --width 640 --height 360 --duration 30
```

## v0.1 的三个关键设计（也是这一版能成的原因）

1. **从零训练**，不在历史 checkpoint 上微调 —— 逃离旧策略盆地的内禀极限环。
2. **主流 LQR 式立摆奖励**（alive bonus − 全状态二次代价），二次井处处有回正梯度，**从奖励结构上排斥极限环**；起摆用能量塑形。
3. **观测里带上一时刻动作 `prev_u`**（7 维），让阻尼控制与 `du` 惩罚可学且满足 Markov。

详见 `docs/02_theory_and_reward.md` 与 `docs/03_lessons_learned.md`。

## 当前边界

v0.1 是**仿真 + 标称模型**的结果，尚未做 sim2real。下一步（`docs/05_sim2real_next.md`）：在本配方上加 domain randomization（电机增益/阻尼/摩擦/延迟/传感器噪声），并对接实机模型与部署链路。
