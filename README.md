# Genesis World Tour

![Genesis World Tour Main Banner](images/teaser.png)

## 📌 项目简介

`Genesis World Tour` 是一个基于新一代物理仿真平台 **Genesis World** 搭建的全栈具身智能（Embodied AI）应用工程与实战指南。

本项目旨在探索 Genesis 平台在**端到端具身智能 VLA 闭环控制、环境程序化自动化生成与鲁棒性压测、极速单卡大规模并发强化学习（RL）、刚柔/刚流多物理场耦合仿真**四个核心场景中的工程落地能力。项目完全基于 Headless 云服务器（NVIDIA A800-40GB）开发，全流程经过严苛的物理与代码验证。

整个项目分为四个循序渐进的阶段（Stage）：

1. **Stage 1**：基于 OpenVLA 大模型的端到端具身智能闭环仿真测试（Franka Panda 机械臂）
2. **Stage 2**：配置驱动的仿真环境自动化生成与批量鲁棒性评估
3. **Stage 3**：基于 PPO 算法的极速单卡大规模并发强化学习（Unitree Go2 四足机器人步态学习）
4. **Stage 4**：多物理场刚柔/刚流耦合与“无穿透”交互仿真（布料折叠、海绵挤压、含水玻璃杯碰倒）

---

## 🚀 阶段详解与演示

### 1. Stage 1：基于 OpenVLA 的端到端闭环仿真测试

在 Stage 1 中，我们在无 GUI 的 Headless 云服务器上成功跑通了“视觉感知 $\to$ OpenVLA 模型推理 $\to$ 动作反归一化与逆运动学（IK）解算 $\to$ 物理步进 $\to$ 视频导出”的完整闭环。

项目选用 **Franka Emika Panda** 机械臂配合开源微调模型 `tshiamor/openvla-mcx-card`，设计了结合视觉推理与确定性状态机（`GripperController`）的抓取与提拉控制方案，并引入双相机架构（224×224 VLA 推理相机 + 640×480 宽视角人类渲染相机），实现了高保真无头监控视频的导出。

* 📖 **详细操作指南**：[Stage 1 详细操作指南 (Wiki)](https://github.com/GimpelZhang/genesis-world-tour/wiki/Stage-1-Guide)
* 📖 **原理深挖**：[VLA 模型与仿真系统的底层通信与控制回路详细解析 (Wiki)](https://github.com/GimpelZhang/genesis-world-tour/wiki/VLA-Sim-Interface)

![Stage 1 OpenVLA Franka Closed-Loop Test](images/stage1.gif)

---

### 2. Stage 2：自动化场景生成与批量鲁棒性评估

Stage 2 构建了一个配置驱动的场景工厂（`scene_factory.py`），能够程序化、规则化地自动生成包含不同目标、随机干扰物（Clutter）、变动光影及相机视角外参扰动的压测场景。

项目引入了包含 8 个典型扰动场景（基线、单干扰物、相机 Y 轴偏移、目标偏离收敛点、多干扰杂乱、强光、相机抬高、复合扰动）的自动化评估矩阵，并编写了完全无需人眼看图的 41 项无图像客观验证门（`verify_stage2.py`），系统地揭示了 VLA 模型对场景内容的鲁棒性与对相机外参的极高敏感性。

* 📖 **详细操作指南**：[Stage 2 详细操作指南 (Wiki)](https://github.com/GimpelZhang/genesis-world-tour/wiki/Stage-2-Guide)

![Stage 2 Procedural Scenes Batch Eval](images/stage2.gif)

---

### 3. Stage 3：极速单卡并发强化学习训练

Stage 3 充分发挥了 Genesis World 在 GPU 并行刚体动力学解算（Taichi CUDA 后端）方面的核心优势。

在单张 NVIDIA A800-40GB GPU 上拉起 **2048 个并发的 Unitree Go2 四足机器人环境**，结合 `rsl_rl`（PPO 算法）实现了惊人的 **151,839 steps/sec** 采样吞吐量。采用主控调度与子进程隔离（Process-Isolation）架构，仅用时约 8 分钟便完成了 100 代 PPO 训练，使机器人从瘫软倒地进化为稳定平稳奔跑，并在 Epoch 0、50、100 节点自动无头渲染导出高清演示视频。

* 📖 **详细操作指南**：[Stage 3 详细操作指南 (Wiki)](https://github.com/GimpelZhang/genesis-world-tour/wiki/Stage-3-Guide)

![Stage 3 Unitree Go2 PPO Locomotion Progress: 0](images/eval_epoch_0_untrained.gif)

![Stage 3 Unitree Go2 PPO Locomotion Progress: 50](images/eval_epoch_50_mid.gif)

![Stage 3 Unitree Go2 PPO Locomotion Progress: 100](images/eval_epoch_100_final.gif)

---

### 4. Stage 4：刚柔/刚流多物理场“无穿透”交互仿真

Stage 4 深入探索了 Genesis World 的统一多物理场求解器，构建了三个具有代表性的高级物理交互场景：

1. **二维柔性布料折叠（`PBD.Cloth`）**：Franka 机械臂下压并横扫红色平铺布料，产生自然的 3D 屈曲与褶皱（Z-range 提升 14.45cm），并使用 `torch.cdist` 进行了 GPU 顶点间距的“零穿透”定量断言。
2. **三维体积海绵挤压（`PBD.Elastic`）**：四面体化的黄色海绵在透明托盘内经历高达 2.3cm 的体积压缩与准静态慢速释放平稳复原。
3. **倾倒玻璃杯与 SPH 液体扩散（`SPH.Liquid`）**：刚体透明玻璃杯（3kg）盛装 SPH 液体水，基于雅可比伪逆运动学推倒玻璃杯，配合 `pysplashsurf`（`vis_mode="recon"`）实现了平滑连续水面的真实溢出与扩散渲染。

* 📖 **详细操作指南**：[Stage 4 详细操作指南 (Wiki)](https://github.com/GimpelZhang/genesis-world-tour/wiki/Stage-4-Guide)

| 布料屈曲折叠仿真 | 海绵 3D 体积挤压仿真 | 玻璃杯装水倾倒 SPH 仿真 |
| :---: | :---: | :---: |
| <br>![Cloth Simulation](images/grasp_full_sequence.gif) | <br>![Sponge Simulation](images/squeeze_full_sequence.gif) | <br>![Glass Water Simulation](images/glass_full_sequence.gif) |

---

## 🔗 Wiki 与文档索引

项目的全部详细部署步骤、踩坑记录、踩坑排查指南及理论解析均已整理至仓库 Wiki 中：

* 🌐 **项目 Wiki 总首页**：[Genesis World Tour Wiki](https://github.com/GimpelZhang/genesis-world-tour/wiki)

---

## 🛠️ 快速开始

```bash
# 1. 克隆本仓库
git clone https://github.com/GimpelZhang/genesis-world-tour.git
cd genesis-world-tour

# 2. 配置激活环境变量 (根据您的 Conda 路径调整)
source /mnt/robot/genesis_vla_env.sh

# 3. 运行 Stage 1 单场景闭环测试
python vla_closed_loop_demo.py --task "Pick up the blue block and place it on the target"

# 4. 运行 Stage 3 强化学习并行训练与评估
cd stage3 && python run_orchestrator.py

# 5. 运行 Stage 4 多物理场仿真与自动断言闸门
cd ../stage4 && python cloth_grasp_demo.py && python verify_stage4.py
```

---

特别感谢 [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world) 官方团队提供的优秀仿真基础设施。
