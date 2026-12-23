# Task A 前视深度与 D1 抬腿

原有的 RGB-D 里程计负责导航。现在同一帧的光轴深度也能送到轮足控制。保留原导航、平地策略、331 维残差网络和 7 个 G2 动作。默认 `off`，原有的全程成绩均来自未启用新模块的版本。

## 用 PPO 学习前后轮的收腿时机

新增可选的 [PPO 时机策略](../tools/d1g2_taska_timing.py)。启动时同时使用 `--terrain_sequence`、`--terrain_actor` 和 `--terrain_timing`。不传时机权重时保留原有控制逻辑。下面的命令在 `task_a` 下运行，需要完整 Isaac Lab 仿真环境。

```bash
models="$(cd ../../ddt-d1-rl-lab && pwd)/d1_mac/results"
bash scripts/run_taska.sh --terrain_mode shadow --terrain_sequence \
    --terrain_actor "$models/p1-43.npz" --terrain_timing "$models/timing/timing.npz" \
    --output outputs/d1-learned-timing-shadow
```

每道确认的台沿进入前向 62 cm 观测范围时，策略读取指令速度、估计级高、前后相邻台沿距离、速度误差及机身俯仰。网络决定两个相对轮轴的收腿距离，计划跟随同一台沿穿过近场盲区。6 个输入映射到 2 个连续动作，经过平滑限幅后范围为 8–24 cm。原有固定提前量和速度分段不再决定时机。几何识别、动作形状、P1 幅度策略及停机保护仍保留。时机计划按米写入 `terrain.jsonl` 的 `timing_plans`，`retract_m` 依次为前轴、后轴。视觉恢复否决、急转或停车时清除计划。

权重由 [D1 Mac 仓库](https://github.com/LYHrmer/ddt-d1-rl-lab/tree/main/d1_mac) 的短距离 MuJoCo 仿真训练。此处只验证了 NumPy 策略和控制接口，未在 Isaac Lab 的 D1+G2 整条赛道或实机上验证。建议先在 `shadow` 模式核对指令。

## 连续台阶与混合地形

新增 `--terrain_sequence`，可与 `--terrain_mode shadow` 或 `assist` 组合。默认关闭。下节单级逻辑仍可独立运行。

[多台沿跟踪](../tools/d1g2_taska_edges.py) 按重力方向校平 10 Hz 前视深度，寻找在至少五列上可见的立面及相邻水平踏面。每条台沿独立确认，至少两次观测，延迟 40 ms，进入相机盲区后按纵向里程推算，最长保留 6 秒。既不假定有几级，也不按固定间距补齐被遮挡的台阶。

[前后腿调度](../tools/d1g2_taska_sequence.py) 分别选择进入动作窗口的台沿。前腿可处理下一阶，同时后腿处理上一阶。针对 34–55 mm 正向上台复用已训练的 P1 增益，按实测台阶高度切换标定的提前量。短直线仿真在 Mac 上使用理想加速度计估算行程。Task A 保留原来的导航、跟速及机身速度输入。多级模式在 `terrain.jsonl` 写入 `edges`，每项为相对机身的有符号距离和单级高差，单位米。

在 [D1 Mac 实验](https://github.com/LYHrmer/ddt-d1-rl-lab/blob/main/d1_mac/MIXED.md) 中测试的是四级 50 mm × 300 mm 上行短段，44/45 组登顶停稳。SDK、G2 负载、完整赛道及真机结果尚未验证。未覆盖更高台阶、下楼或转弯。

## 单级模式

- [深度几何与台沿跟踪](../tools/d1g2_taska_depth.py) 由本仓库和 [D1 Mac 训练端](https://github.com/LYHrmer/ddt-d1-rl-lab/tree/main/d1_mac) 共用。使用前置 RGB-D 的光轴 Z 深度，单位米。640×480 图像按 10 Hz 更新，取 9 列 × 120 行。实时内参沿用导航的像素中心校正。默认俯角 30°，光心相对机身在前方 407.5 mm、上方 100 mm。这是仿真外参，未验证实物支架。
- 重力方向用于校平。对直立台沿和两侧平台做多列一致性检查，延迟 40 ms 并至少观测两次，再按 50 Hz 推算距离。Task A 使用 81 维本体观测的机身速度，Mac 使用陀螺仪与编码器。未向策略传入赛道坐标或真实台阶尺寸。
- [策略接口](../tools/d1g2_taska_lift.py) 读取 24 维输入，以六个增益调制预设的前后腿动作。仅针对正对、高度估计 34–46 mm 的单级上台。映射到 23 维动作中的大腿、小腿与轮速，保持髋和 G2 通道。零前速、急转、恢复停机或大倾角时清除跟踪。超过 3.2 秒没有新有效台沿时过期。
- [原赛道](../source/atec_rl_lab/atec_rl_lab/tasks/task_a/terrain.py) 的楼梯高 50–200 mm、踏面宽 300 mm。多级楼梯可见至少三个一致台面时记录上下行方向和高差，取消单级动作。遮挡时可能无法识别，空结果不能解释为平地。没有把 4 cm 抬腿策略用于攀登正式楼梯。

## 验证与运行

在 `task_a` 目录，仅安装 NumPy 即可运行接口测试。

```bash
python -m unittest tools.test_d1g2_taska_lift tools.test_d1g2_taska_edges tools.test_d1g2_taska_timing
```

如将两个仓库并列克隆，在原 Isaac Lab 环境、原厂 D1+G2 资源及赛道资产已就绪时，可以先运行只记录建议的模式。脚本接受额外参数。

```bash
actor="$(cd ../../ddt-d1-rl-lab && pwd)/d1_mac/results/p1-42.npz"
bash scripts/run_taska.sh --terrain_mode shadow --terrain_sequence --terrain_actor "$actor" \
    --output outputs/d1-depth-shadow
```

`shadow` 把距离、高度、观测年龄、楼梯观测和建议动作写入 `terrain.jsonl`，原控制指令不变。只有显式使用 `--terrain_mode assist` 才叠加动作，限仿真。请在新输出目录中比较。现有验证包括 NumPy 接口测试和 Mac MuJoCo 单级及四级台阶，并未运行带新分支的 Isaac Lab 整条赛道。

[指令样本](../tools/d1g2_taska_commands.json) 来自仓库两次完整仿真中的纵向速度，每 0.5 秒一条，保留原始提交与行号。它们供 Mac 短场景对照使用，不含原始图像、姿态或转向的回放。
