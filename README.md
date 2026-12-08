# 变工况下四足机器人运动姿态异常检测与实际验证（ROS 2 机载与离线闭环）

本工作区面向大创课题**“变工况下四足机器人运动姿态异常检测与实际验证”**，在机载小电脑上跑通 **“单片机遥测采集 → 实时查看 → 按试次录制与日志打包 → 离线训练与回放 → 在线推理部署”** 全闭环。

针对远程作业中操作员无法直观判断机器人细微故障（如负载下动作响应过慢、转向迟缓、重心不稳/侧倾摆动）的场景，本工程提供统一接口：
1. **单片机遥测采集节点 (`stm32_telemetry_node`)**：通过串口/USB 接收 STM32 数据（支持模拟源与真机同话题、同消息类型切换），区分反馈电流与力矩，输出链路频率、丢帧计数、断连/旧值状态和时钟偏移。
2. **试次录制与日志打包节点 (`trial_logger_node`)**：按试次自动保存原始 `rosbag2`、试次元信息 `trial_manifest.json`、跨平台 `telemetry_log.jsonl` 以及对齐后的离线训练集 `packed_dataset.npz`；支持 `/experiment/event` 实时打点。
3. **独立姿态异常推理节点 (`inference_node`)**：仅订阅底盘与 IMU，维护严格因果的最近 `L` 帧滑窗和有效掩码 `mask`，提供可替换的 `predict(window, mask)` 接口。首版默认占位模式显式标为 `UNLOADED / 未加载模型` 且禁止报警；离线练好模型后直接切换参数即可部署上线。
4. **开发机离线训练与评估套件 (`offline/`)**：直接读取机载打包好的试次日志，使用与在线节点**完全一致**的特征提取与因果滑窗逻辑训练和评测模型，离线效果达标后再导出轻量级模型产物部署到机载电脑。

---

## 目录结构

```text
quadruped_anomaly_detection/
├── src/
│   ├── quadruped_telemetry_msgs/   # 自定义 ROS 2 消息与启停录制服务
│   └── quadruped_onboard/          # 3 个核心 ROS 2 节点、协议解析、滑窗、模型接口与 Launch
│       ├── config/
│       │   ├── onboard_params.yaml           # 串口、关节顺序、单位缩放、滑窗与模型配置
│       │   └── stm32_protocol_example.yaml   # 与电控对齐的 STM32 帧结构与校验说明
│       └── launch/
│           ├── onboard_bringup.launch.py     # 一键启动采集、可选雷达、录制与推理
│           └── replay_inference.launch.py    # 离线 rosbag2 驱动同一个 inference_node
├── offline/
│   ├── requirements.txt            # 开发机离线训练与出图依赖（无需 ROS 2）
│   ├── dataset_utils.py            # 试次日志读取、事件区间打标与变工况模拟数据生成
│   ├── train_anomaly_model.py      # 多工况离线训练脚本，导出 .npz + .json 模型产物
│   └── evaluate_offline.py         # 离线回放指标评测（AUROC / F1 / 延迟）与可选 PNG 出图
├── scripts/
│   ├── build.sh                    # 一键编译 ROS 2 工作区（自动隔离用户目录 setuptools）
│   ├── live_monitor.py             # 终端实时看板（频率、丢帧、8关节、IMU、推理状态）
│   ├── record_trial.sh             # 启动/停止单试次录制
│   ├── tag_event.sh                # 一键发送 /experiment/event 标记
│   ├── sniff_serial.py             # 只读 STM32 串口嗅探器（绝不发控制帧，联调排错用）
│   ├── verify_e2e_ros2.sh          # 5 步端到端自动验收脚本（采集/打点/韧性/回放）
│   └── demo_onboard_live_inference.sh # 已训练模型在线故障注入与推理测速脚本
├── bags/                           # 按试次保存的 rosbag2 与打包日志（含模拟样例 sim_sample_bag）
├── models/                         # 离线训练导出的可部署模型产物
└── LICENSE                         # MIT 开源协议
```

---

## 话题与接口一览

| 话题 / 服务 | 类型 | 说明 |
| :--- | :--- | :--- |
| `/robot/command` | `RobotCommand` | 运动指令 (`vx, vy, wz`)、模式、8 路关节目标角、下位机时间戳、帧序号、接收时间、新帧标志 |
| `/robot/joints` | `RobotJoints` | 8 路实测角、转速、**反馈电流 (`feedback_current_a`)**（显式与力矩分离）、逐关节有效位 |
| `/robot/imu` | `RobotImu` | 姿态（四元数 + RPY）、角速度、加速度、下位机时间戳、帧序号、接收时间 |
| `/robot/telemetry_status` | `TelemetryStatus` | 实时连接状态、旧值标志、发布/接收频率、最后收包时间、丢帧计数、CRC 错误计数、时钟偏移 |
| `/robot/imu/raw`, `/robot/joints/state` | `sensor_msgs/Imu`, `JointState` | 标准 ROS 2 镜像话题，便于 RViz2 / PlotJuggler 直接可视化 |
| `/experiment/event` | `ExperimentEvent` | 操作者事件打点（`motion_start`、`disturbance_on`、`disturbance_off`、`video_sync` 等） |
| `/diagnostics/anomaly` | `AnomalyDiagnosis` | 评分对应时间、模型状态、异常分数、阈值、报警标志、窗口完整度及可解释姿态指标 |
| `/trial_logger/start`, `/trial_logger/stop` | `StartTrial`, `StopTrial` | 按试次开始/停止录制并自动打包离线训练日志 |

---

## 快速上手（ROS 2）

### 1. 编译工作区

```bash
cd quadruped_anomaly_detection
./scripts/build.sh
source /opt/ros/humble/setup.bash
source install/setup.bash
```

> 若机载小电脑 `~/.local` 下安装了新版 `setuptools` / `numpy`，`build.sh` 已内置 `PYTHONNOUSERSITE=1` 自动隔离；运行 ROS 2 节点时同样建议加上 `PYTHONNOUSERSITE=1` 与独立 `ROS_DOMAIN_ID`（避免与比赛导航栈冲突）。

### 1.5 真机联调前只读串口检查（可选）

接入 STM32 前，可先用只读嗅探工具核对波特率、原始十六进制帧与 CRC-16（**严格只读，绝不向机器人发送任何字节**）：

```bash
python3 scripts/sniff_serial.py --port /dev/ttyUSB0 --baud 460800 --duration 10
```

### 2. 一键启动采集 + 占位推理 + 60 秒连续录制（模拟模式）

```bash
ros2 launch quadruped_onboard onboard_bringup.launch.py \
  source_mode:=mock \
  enable_lidar:=false \
  enable_inference:=true \
  model_type:=placeholder \
  auto_record:=true \
  trial_id:=sim_demo_60s \
  mock_gait:=mixed \
  mock_payload_kg:=2.0 \
  record_duration_sec:=60.0
```

> 切换为真机 STM32 串口时，只需改为 `source_mode:=serial serial_port:=/dev/ttyUSB0 baudrate:=460800`；如需同时录制雷达原始话题，设置 `enable_lidar:=true`（关闭或拔掉雷达后，底盘、IMU 和录制均不受影响）。

### 3. 实时查看数据与链路状态

在新终端中执行（需先 `source install/setup.bash`）：

```bash
python3 scripts/live_monitor.py
```

或使用标准 ROS 2 命令查看单个话题：

```bash
ros2 topic echo /robot/telemetry_status
ros2 topic echo /diagnostics/anomaly
```

### 4. 手动开始/停止试次录制与事件打点

如果不使用 `auto_record:=true`，可以随时按试次手动启停：

```bash
# 开始试次录制
./scripts/record_trial.sh start \
  --trial-id real_trot_load3kg_01 \
  --gait trot \
  --payload 3.0 \
  --condition overload_test \
  --note "3kg 负重直行与侧向扰动"

# 动作开始 / 施加扰动 / 解除扰动 / 视频同步打点
./scripts/tag_event.sh motion_start --label "trot_start"
./scripts/tag_event.sh disturbance_on --label "slow_response" --note "施加负载扰动"
./scripts/tag_event.sh disturbance_off --label "slow_response" --note "撤除扰动"
./scripts/tag_event.sh video_sync --label "clap_sync_1"

# 停止试次并自动生成 packed_dataset.npz 与 trial_manifest.json
./scripts/record_trial.sh stop --note "trial completed"
```

在模拟模式下，也可以实时向 `stm32_telemetry_node` 注入故障（测试在线检测与打点对齐）：

```bash
ros2 param set /stm32_telemetry_node mock_fault_mode slow_response
ros2 param set /stm32_telemetry_node mock_fault_severity 0.85
```

### 5. 关闭实时采集，用录制好的 bag 驱动同一个推理节点回放

```bash
ros2 launch quadruped_onboard replay_inference.launch.py \
  bag_path:=bags/sim_demo_60s/rosbag2 \
  model_type:=placeholder
```

查看回放中的事件标记及推理窗口输出：

```bash
ros2 topic echo /experiment/event
ros2 topic echo /diagnostics/anomaly
```

---

## 开发机离线训练 → 机载在线部署闭环

把机载电脑 `bags/<trial_id>/` 目录拷到开发机后（**开发机无需安装 ROS 2**，只需 Python 3 + NumPy）：

### 1. 离线训练（变工况多试次）

使用已录制的正常多工况试次训练：

```bash
python3 offline/train_anomaly_model.py \
  --normal-trials bags/trial_normal_0kg bags/trial_normal_2kg bags/trial_normal_4kg \
  --val-trials bags/trial_fault_overload \
  --output models/posture_anomaly_v1.npz
```

若真机数据尚未采集，可直接用内置变工况模拟数据一键跑通离线训练、指标评测与诊断曲线出图（先 `pip install -r offline/requirements.txt`）：

```bash
python3 offline/train_anomaly_model.py --generate-demo-data --output models/posture_anomaly_v1.npz
python3 offline/evaluate_offline.py \
  --trials bags/demo_offline/sim_fault_slow_response_4kg \
           bags/demo_offline/sim_fault_steering_sluggish_3kg \
           bags/demo_offline/sim_fault_com_instability_5kg \
  --artifact models/posture_anomaly_v1.npz \
  --report-json bags/demo_offline/eval_report.json \
  --plot-dir bags/demo_offline/plots
```

### 2. 部署训练好的模型到机载 `inference_node`

将 `models/posture_anomaly_v1.npz` 和 `models/posture_anomaly_v1.json` 拷回机载电脑，通过参数切换即可启用在线推理与远程异常报警：

```bash
ros2 launch quadruped_onboard onboard_bringup.launch.py \
  source_mode:=serial \
  serial_port:=/dev/ttyUSB0 \
  model_type:=artifact \
  artifact_path:=$PWD/models/posture_anomaly_v1.npz
```

### 3. 替换为自定义深度学习/机器学习模型（PyTorch / ONNX / Sklearn 等）

只需继承 `BaseAnomalyModel` 实现 `predict(window, mask) -> PredictionResult`，启动时传入：

```bash
model_type:=custom custom_model_class:=my_models.tcn_detector:TcnAnomalyDetector artifact_path:=models/tcn.onnx
```

---

## 首版验收状态（模拟已通过 vs. 真机待验收）

- **已通过测试（单元测试 + ROS 2 端到端验收 + 机载小电脑实测）**：
  - [x] STM32 帧编解码、CRC-16 错帧过滤、噪声重同步、丢帧计数、关节顺序重排与单位缩放；
  - [x] 严格因果滑窗 `(L, D)` + 有效掩码 `mask`、异步通道 `last_true_update_stamp` 旧值冻结屏蔽、断流后自动重新预热；
  - [x] 占位模型显式标为 `UNLOADED / 未加载模型` 且禁止报警；
  - [x] `scripts/verify_e2e_ros2.sh` 5 步端到端自动验收通过（50 Hz 采集、`/experiment/event` 打点、强杀推理不断录、关雷达不断录、bag 回放复用同一推理节点）；
  - [x] 机载 x86 小电脑（Ubuntu 22.04 + ROS 2 Humble）实测在线推理：`0.085 ms`/窗（`50×54`）、单节点约 `57 MB` 内存，动态注入响应过慢与重心不稳故障均秒级报警并自动恢复；
  - [x] 变工况离线训练（0~5 kg 多步态）并在响应过慢、转向迟缓、重心不稳故障试次上完成量化评测（AUROC `0.95~0.99`，延迟 `0.12~0.20 s`）。
  - 注：仓库内置的 `bags/sim_sample_bag/` 为轻量化 10 秒模拟样例包（减小 Git 体积）；按上方第 2 节命令即可一键录制 60 秒完整样例包。
- **真机待验收项（待电控 STM32 与实体雷达接入后完成）**：
  - [ ] 与电控最终核对 [stm32_protocol_example.yaml](src/quadruped_onboard/config/stm32_protocol_example.yaml) 中的帧格式、字节序、坐标系符号与反馈电流单位；
  - [ ] 实体 STM32 串口 60 秒连续录制与真机 `rosbag2` 回放验证；
  - [ ] 实体雷达热拔插 / 开关切换及推理节点强制退出不中断底盘录制的现场验证。
