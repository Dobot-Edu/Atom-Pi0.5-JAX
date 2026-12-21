# Atom 部署 Pi0.5（JAX）手册

[中文](README.zh.md) | [English](README.md)

![OS Ubuntu 22.04](https://img.shields.io/badge/OS-Ubuntu%2022.04-E95420?logo=ubuntu&logoColor=white)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![ML JAX](https://img.shields.io/badge/ML-JAX-6850BD)
![LeRobot v2.1](https://img.shields.io/badge/LeRobot-v2.1-AC6100?logo=huggingface&logoColor=white)
![Policy Pi0.5](https://img.shields.io/badge/Policy-Pi0.5-6953B8)

版本：V1.0  
日期：2026-06-09  
代码详情见X-Trainer-Pi0.5-JAX

---

## 1. 文档目标

本文档用于指导在人形 Atom 机器人上完成 Pi0.5（JAX）部署、训练和真实机器人推理验证。本文以当前目录下的 `Dobot-PI05-Finetune` 项目代码为准，覆盖以下流程：

1. 部署 OpenPI / Pi0.5（JAX）训练与推理环境。
2. 将 Atom 采集数据转换为 OpenPI 可读取的 LeRobot v2.1 数据集。
3. 计算 normalization statistics，并执行 Pi0.5 全参微调或 LoRA 微调。
4. 启动 OpenPI policy server，通过 Atom real client 控制真实机器人运行推理。
5. 给出常见问题排查和最小验收清单。


---

## 2. 总体架构

### 2.1 端到端流程

```text
Atom 机器人硬件与相机检查
    -> 遥操作采集 raw collect_data 或 HDF5 episodes
    -> Atom raw/HDF5 数据转换为 LeRobot v2.1
    -> OpenPI 读取 LeRobot dataset
    -> 计算 Atom norm stats
    -> Pi0.5 全参微调或 LoRA 微调
    -> 启动 policy server
    -> Atom real client 连接 server
    -> DDS 上肢控制与真实机器人推理验证
```

### 2.2 项目分工

| 模块 | 当前目录 | 职责 |
|---|---|---|
| OpenPI / Pi0.5 | `Dobot-PI05-Finetune` | Pi0.5 JAX 模型、训练配置、norm stats、checkpoint、policy server。 |
| Atom 数据转换 | `Dobot-PI05-Finetune/examples/atom_real` | raw collect_data / HDF5 到 LeRobot v2.1 的转换脚本。 |
| Atom 推理 client | `Dobot-PI05-Finetune/examples/atom_real/main.py` | 连接 policy server，读取相机和机器人状态，发送 action。 |
| Atom 环境封装 | `Dobot-PI05-Finetune/examples/atom_real/env.py` | 三路图像、28 维状态、动作平滑和 DDS 控制封装。 |
| Atom DDS 控制 | `Dobot-PI05-Finetune/examples/atom_real/hardware` | 内置 Atom 上肢和灵巧手 DDS 控制代码。 |

### 2.3 关键数据契约

| 字段 | 形状 | 含义 |
|---|---:|---|
| `observation.state` | `(28,)` | Atom 状态。顺序为 `left_arm(7), left_hand(6), right_arm(7), right_hand(6), head(2)`。 |
| `action` | `(28,)` | Atom 动作。维度顺序必须与 state 完全一致。 |
| `observation.images.top` | image | 顶部或全局视角 RGB 图像。 |
| `observation.images.left_wrist` | image | 左腕相机 RGB 图像，可缺省，但正式部署建议提供。 |
| `observation.images.right_wrist` | image | 右腕相机 RGB 图像，可缺省，但正式部署建议提供。 |
| `task` / `prompt` | string | 语言任务描述，训练和推理应保持语义一致。 |

当前 Atom policy transform 位于：

```text
Dobot-PI05-Finetune/src/openpi/policies/atom_policy.py
```

关键约定：

1. `AtomInputs` 要求 `observation.state` 至少 28 维。
2. camera key 固定为 `top`、`left_wrist`、`right_wrist`。
3. 推理时图像会被 resize/pad 到 `224x224`，并转换为 `uint8`。
4. 训练时只对 14 个手臂关节维度使用 delta action，手部和头部维度保持 absolute action。

---

## 3. 硬件和软件前置条件

### 3.1 硬件组成

| 硬件 | 数量 | 用途 |
|---|---:|---|
| Dobot Atom 人形机器人 | 1 | 上肢、灵巧手、头部执行动作。 |
| 顶部 / 全局相机 | 1 | 提供 `observation.images.top`。可使用 UVC/OpenCV 相机或 RealSense。 |
| 左腕 RealSense 相机 | 1 | 提供 `observation.images.left_wrist`。 |
| 右腕 RealSense 相机 | 1 | 提供 `observation.images.right_wrist`。 |
| GPU 服务器 | 1 | Pi0.5 训练和 policy server 推理。 |
| 机器人控制机 | 1 | 连接 Atom DDS、相机，并运行 Atom real client。 |

### 3.2 推荐系统环境

| 环境 | 建议 |
|---|---|
| OS | Ubuntu 22.04。 |
| Python | Python 3.11。 |
| GPU | LoRA 微调建议 RTX 4090 级别起步；全参微调建议 A100 80GB / H100 或多卡 FSDP。 |
| CUDA/JAX | 项目依赖固定为 `jax[cuda12]==0.5.3`。 |
| 依赖管理 | 使用 `uv`。 |
| 机器人 runtime | 需要 Atom DDS 运行环境；`cyclonedds` 仅在 `atom-runtime` 依赖组中安装。 |

### 3.3 网络约定

推荐使用远程推理模式：

```text
GPU 服务器：运行 policy server，默认监听 0.0.0.0:8000
机器人控制机：运行 examples.atom_real.main，通过 websocket 访问 GPU 服务器
```

部署前确认机器人控制机可以访问 GPU 服务器端口：

```bash
ping <policy_server_ip>
nc -vz <policy_server_ip> 8000
```

如果网络有防火墙，需要放行 policy server 的端口，默认是 `8000`。

---

## 4. 环境部署

### 4.1 OpenPI / Pi0.5 环境

在训练机或 policy server 机器上：

```bash
cd /path/to/Dobot-PI05-Finetune
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

当前 `pyproject.toml` 的关键依赖包括：

```text
Python >= 3.11
jax[cuda12] == 0.5.3
flax == 0.10.2
orbax-checkpoint == 0.11.13
torch == 2.7.1
transformers == 4.53.2
lerobot git rev = 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
```

说明：

1. `lerobot` 版本已在 `pyproject.toml` 中固定，不建议随意升级。
2. 如果要从 `gs://openpi-assets` 下载 base checkpoint，训练机需要能访问 Google Cloud Storage。
3. 如果不能访问外网，应提前把 `openpi-assets/checkpoints/pi05_base` 下载到本地，并把训练配置中的 `weight_loader` 路径改成本地路径。

验证 Atom 配置是否可读：

```bash
uv run python -c "from openpi.training import config; [print(n, '->', config.get_config(n).name) for n in ['pi05_atom', 'pi05_atom_finetune', 'pi05_atom_lora_finetune', 'pi05_atom_lora_r64_finetune']]"
```

### 4.2 Atom runtime 环境

在机器人控制机上：

```bash
cd /path/to/Dobot-PI05-Finetune
uv sync --group atom-runtime
uv pip install -r examples/atom_real/requirements.txt
```

`examples/atom_real/requirements.txt` 包含：

```text
openpi-client
numpy
opencv-python
tyro
pyrealsense2
h5py
Pillow
```

`atom-runtime` 额外包含：

```text
cyclonedds==0.10.5
```

如果 `cyclonedds` 安装失败，通常是系统缺少 CycloneDDS C 库。处理方式：

1. 安装 CycloneDDS 系统库。
2. 设置 `CYCLONEDDS_HOME` 或 `CMAKE_PREFIX_PATH` 指向 CycloneDDS 安装前缀。
3. 重新执行 `uv sync --group atom-runtime`。

### 4.3 最小导入检查

训练机：

```bash
uv run python -c "import jax; from openpi.training import config; print(jax.devices()); print(config.get_config('pi05_atom').name)"
```

机器人控制机：

```bash
uv run python -c "import cv2, numpy, tyro; from openpi_client import websocket_client_policy; print('atom runtime deps ok')"
```

---

## 5. Atom 数据采集约定

当前仓库不直接提供完整遥操作采集入口，Pi0.5 训练侧要求你把 Atom 采集结果整理成以下两种输入之一：

1. raw `collect_data` episode 文件夹。
2. `.hdf5` / `.h5` episode 文件。

采集程序可以来自 Atom 既有遥操作工具，但输出必须满足本节的数据结构。

### 5.1 raw collect_data 结构

转换脚本支持的 raw 结构为：

```text
collect_data/
  <episode_id>/
    top_left/*.jpg
    top_right/*.jpg
    wrist_left/*.jpg
    wrist_right/*.jpg
    observation/*.pkl
```

每个 `observation/*.pkl` 至少应包含：

```python
{
    "obs": np.ndarray,     # shape: (28,)
    "action": np.ndarray,  # shape: (28,)
}
```

字段映射：

| raw 字段 | LeRobot 字段 |
|---|---|
| `top_left` 或 `top_right` | `observation.images.top` |
| `wrist_left` | `observation.images.left_wrist` |
| `wrist_right` | `observation.images.right_wrist` |
| `obs` | `observation.state` |
| `action` | `action` |

### 5.2 HDF5 结构

HDF5 转换脚本支持的结构为：

```text
episode_xxx.hdf5
  action                         (T, 28)
  observations/qpos              (T, 28)
  observations/images/top_left   (T, Nbytes)
  observations/images/wrist_left (T, Nbytes)
  observations/images/wrist_right(T, Nbytes)
```

脚本会先把 HDF5 解包成临时 raw 结构，再复用 raw 转 LeRobot 逻辑。

### 5.3 数据质量要求

正式训练前建议：

1. 先采集 2 到 5 条短 episode 做 pipeline smoke test。
2. 每条 episode 的 `observation`、顶部图像、左右腕图像帧数应对齐。
3. `obs` 和 `action` 必须是 28 维，且无 NaN/Inf。
4. 顶部相机和腕部相机视角应覆盖任务关键物体、双手和目标区域。
5. 任务语言描述应固定，例如 `pick and place`，转换、训练和推理使用同一语义。

检查 episode 数量：

```bash
find /path/to/collect_data -maxdepth 1 -mindepth 1 -type d | wc -l
```

检查某条 episode 帧数：

```bash
find /path/to/collect_data/<episode_id>/observation -name "*.pkl" | wc -l
find /path/to/collect_data/<episode_id>/top_left -name "*.jpg" | wc -l
find /path/to/collect_data/<episode_id>/wrist_left -name "*.jpg" | wc -l
find /path/to/collect_data/<episode_id>/wrist_right -name "*.jpg" | wc -l
```

---

## 6. Raw / HDF5 转 LeRobot v2.1

### 6.1 为什么必须转换

OpenPI 训练入口基于 LeRobot dataset loader。Atom 原始采集文件夹和 HDF5 文件不能直接被 `scripts/train.py` 稳定读取，因此需要转换为 LeRobot v2.1 数据集：

```text
Atom raw/HDF5
    -> LeRobot v2.1 dataset
    -> LeRobotAtomDataConfig
    -> AtomInputs / AtomOutputs
    -> Pi0.5 training batch
```

### 6.2 raw collect_data 转换

推荐命令：

```bash
cd /path/to/Dobot-PI05-Finetune

uv run examples/atom_real/convert_raw_to_lerobot_2_1.py \
  --raw_root /path/to/collect_data \
  --output_root /path/to/lerobot_atom_v21 \
  --repo_id your_hf_username/my_atom_dataset \
  --robot_type dobot_atom_upper \
  --task "pick and place" \
  --top_camera top_left \
  --fps 30 \
  --use_videos \
  --overwrite_output
```

如果更合适的顶部视角来自 `top_right`：

```bash
uv run examples/atom_real/convert_raw_to_lerobot_2_1.py \
  --raw_root /path/to/collect_data \
  --output_root /path/to/lerobot_atom_v21 \
  --repo_id your_hf_username/my_atom_dataset \
  --task "pick and place" \
  --top_camera top_right \
  --overwrite_output
```

快速 smoke test，不编码视频：

```bash
uv run examples/atom_real/convert_raw_to_lerobot_2_1.py \
  --raw_root /path/to/collect_data \
  --output_root /tmp/atom_lerobot_v21_smoke \
  --repo_id local/atom_smoke \
  --task "pick and place" \
  --no_videos \
  --max_episodes 1 \
  --max_frames_per_episode 20 \
  --overwrite_output
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--top_camera` | `top_left` | 可选 `top_left` 或 `top_right`，导出为 `observation.images.top`。 |
| `--use_videos` / `--no_videos` | `--use_videos` | 正式训练建议使用视频；调试可用 `--no_videos`。 |
| `--vcodec` | `h264` | 可选 `h264`、`hevc`、`libsvtav1`。 |
| `--skip_first_frames` | `0` | 跳过 episode 开头若干帧。 |
| `--min_frames` | `10` | 低于该帧数的 episode 会被跳过。 |
| `--skip_bad_frames` | true | 遇到坏帧时跳过，调试严格模式可用 `--fail_on_bad_frames`。 |

### 6.3 HDF5 转换

```bash
cd /path/to/Dobot-PI05-Finetune

uv run examples/atom_real/convert_hdf5_to_lerobot_2_1.py \
  --raw_root /path/to/atom_hdf5_dataset \
  --output_root /path/to/lerobot_atom_v21 \
  --repo_id your_hf_username/my_atom_dataset \
  --robot_type dobot_atom_upper \
  --task "pick and place" \
  --fps 30 \
  --use_videos \
  --overwrite_output
```

HDF5 转换只使用 `top_left` 作为顶部图像来源。如果采集数据中顶部主视角不是 `top_left`，应先整理 HDF5 字段或改用 raw 转换流程。

### 6.4 LeRobot 输出结构

转换后的数据集根目录大致为：

```text
/path/to/lerobot_atom_v21/
  data/
    chunk-000/
      episode_000000.parquet
      ...
  videos/
    chunk-000/
      observation.images.top/
      observation.images.left_wrist/
      observation.images.right_wrist/
  meta/
    info.json
    stats.json
    tasks.jsonl
    episodes.jsonl
    episodes_stats.jsonl
```

正式训练时，建议把输出目录放在 Hugging Face LeRobot cache 下，并让 `HF_LEROBOT_HOME` 指向该 cache：

```bash
export HF_LEROBOT_HOME=/path/to/lerobot_cache
```

例如：

```text
$HF_LEROBOT_HOME/your_hf_username/my_atom_dataset/
```

---

## 7. 计算 Atom Norm Stats

### 7.1 作用

Pi0.5 会对 proprioceptive state 和 action 做归一化。新 Atom 数据集训练前应计算当前任务数据的 normalization statistics，并确保训练和推理使用同一套 stats。

当前脚本：

```text
Dobot-PI05-Finetune/scripts/compute_norm_stats.py
```

它会统计：

```text
state
actions
```

并写入：

```text
assets/<config_name>/<asset_id>/
```

### 7.2 计算命令

推荐先用少量帧 smoke test：

```bash
cd /path/to/Dobot-PI05-Finetune

HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
uv run scripts/compute_norm_stats.py \
  pi05_atom_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --batch-size 8 \
  --num-workers 0 \
  --max-frames 1000
```

正式计算：

```bash
HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
uv run scripts/compute_norm_stats.py \
  pi05_atom_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --batch-size 32 \
  --num-workers 2
```

预期输出类似：

```text
Writing stats to: /path/to/Dobot-PI05-Finetune/assets/pi05_atom_finetune/atom
```

### 7.3 注意事项

1. `--data.repo-id` 必须与 LeRobot 数据集 `repo_id` 一致。
2. `--data.assets.asset-id atom` 要与训练和推理配置保持一致。
3. 如果本地 cache 已有数据且不希望访问 Hugging Face Hub，设置 `HF_HUB_OFFLINE=1`。
4. 如果 stats 计算报 NaN/Inf，优先检查 raw 数据中的 `obs` 和 `action`。

---

## 8. Pi0.5 全参微调

### 8.1 适用场景

全参微调会更新 Pi0.5 模型主体参数，适合以下情况：

1. 有充足 GPU 显存或多卡资源。
2. Atom 任务和 base distribution 差异较大。
3. 数据量较多，并希望尽可能提高任务性能。

如果只有单张 RTX 4090 级别 GPU，建议优先尝试 LoRA。

### 8.2 关键配置

全参微调配置名：

```text
pi05_atom_finetune
```

当前配置特征：

```python
model = pi0_config.Pi0Config(pi05=True)
data = LeRobotAtomDataConfig(
    repo_id="your_hf_username/my_atom_dataset",
    assets=AssetsConfig(asset_id="atom"),
    base_config=DataConfig(prompt_from_task=True),
)
weight_loader = CheckpointWeightLoader("/home/dobot/gbw/openpi-assets/checkpoints/pi05_base/params")
num_train_steps = 20_000
batch_size = 32
```

注意：当前 `config.py` 中的 `weight_loader` 是开发机绝对路径。正式部署前必须确认该路径存在，或改为你的本地 pi05 base checkpoint 路径，例如：

```text
/path/to/openpi-assets/checkpoints/pi05_base/params
```

也可以根据实际网络条件改为可访问的远程路径。

### 8.3 Smoke training

先跑 50 到 100 step，确认数据、stats、checkpoint、显存链路正确：

```bash
cd /path/to/Dobot-PI05-Finetune

HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
  pi05_atom_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --exp-name atom_full_smoke \
  --batch-size 1 \
  --num-train-steps 50 \
  --num-workers 0 \
  --overwrite
```

### 8.4 正式训练

```bash
HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
uv run scripts/train.py \
  pi05_atom_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --exp-name atom_full_<task>_<date> \
  --batch-size 32 \
  --num-train-steps 20000 \
  --save-interval 1000 \
  --keep-period 5000 \
  --overwrite
```

如果 OOM，按顺序处理：

1. 降低 `--batch-size`。
2. 降低 `--num-workers`。
3. 设置 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`。
4. 使用多卡并配置 `--fsdp-devices`。
5. 改用 LoRA 微调。

### 8.5 输出 checkpoint

默认 checkpoint 目录：

```text
checkpoints/<config_name>/<exp_name>/<step>/
```

示例：

```text
checkpoints/pi05_atom_finetune/atom_full_pick_place_20260609/20000/
```

训练完成后应确认 checkpoint 能找到 Atom norm stats：

```text
assets/pi05_atom_finetune/atom/
```

或者 checkpoint 中包含等价的 `assets/atom`。

---

## 9. Pi0.5 LoRA 微调

### 9.1 适用场景

LoRA 微调适合显存有限、希望快速适配 Atom 任务的场景。当前配置会：

1. 使用 Pi0.5 base checkpoint 初始化。
2. 在 Gemma / action expert 相关层使用 LoRA variant。
3. 冻结非 LoRA 参数，只训练 adapter 参数。
4. 关闭 EMA，减少不必要的训练状态。

### 9.2 配置名称

| 配置 | 特点 | 建议 |
|---|---|---|
| `pi05_atom_lora_finetune` | 默认 LoRA rank，显存压力较低。 | 先用作 baseline。 |
| `pi05_atom_lora_r64_finetune` | r64 LoRA，容量更大。 | baseline 跑通后再尝试。 |

当前配置默认：

```text
pi05_atom_lora_finetune:     num_train_steps=20_000, batch_size=8
pi05_atom_lora_r64_finetune: num_train_steps=40_000, batch_size=8
```

### 9.3 LoRA smoke training

```bash
cd /path/to/Dobot-PI05-Finetune

HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
  pi05_atom_lora_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --exp-name atom_lora_smoke \
  --batch-size 4 \
  --num-train-steps 100 \
  --num-workers 0 \
  --overwrite
```

### 9.4 LoRA 正式训练

```bash
HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
  pi05_atom_lora_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --exp-name atom_lora_<task>_<date> \
  --batch-size 8 \
  --num-train-steps 20000 \
  --save-interval 1000 \
  --keep-period 5000 \
  --overwrite
```

r64 训练示例：

```bash
HF_LEROBOT_HOME=/path/to/lerobot_cache \
HF_HUB_OFFLINE=1 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
  pi05_atom_lora_r64_finetune \
  --data.repo-id your_hf_username/my_atom_dataset \
  --data.assets.asset-id atom \
  --exp-name atom_lora_r64_<task>_<date> \
  --batch-size 4 \
  --num-train-steps 40000 \
  --save-interval 1000 \
  --keep-period 5000 \
  --overwrite
```

### 9.5 LoRA 配置检查

```bash
uv run python -c "from openpi.training import config; cfg=config.get_config('pi05_atom_lora_finetune'); print(cfg.name); print(cfg.model); print(cfg.freeze_filter); print(cfg.ema_decay)"
```

应确认：

1. `model` 中使用 `gemma_2b_lora` 和 `gemma_300m_lora`。
2. `freeze_filter` 冻结非 LoRA 参数。
3. `ema_decay=None`。
4. `repo_id` 和 `asset_id` 指向当前 Atom 数据集和 stats。

---

## 10. Policy Server 部署

### 10.1 Base smoke test

在 GPU 服务器上启动默认 Atom policy：

```bash
cd /path/to/Dobot-PI05-Finetune

uv run scripts/serve_policy.py \
  --env ATOM \
  --port 8000
```

等价 checkpoint 形式：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom \
  --policy.dir openpi-assets/checkpoints/pi05_base \
  --port 8000
```

当前 `scripts/serve_policy.py` 中，Atom 默认 checkpoint 为：

```text
config = pi05_atom
dir    = openpi-assets/checkpoints/pi05_base
```

### 10.2 加载训练好的 Atom checkpoint

全参 checkpoint 示例：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_finetune \
  --policy.dir /path/to/Dobot-PI05-Finetune/checkpoints/pi05_atom_finetune/<exp_name>/<step> \
  --port 8000
```

LoRA checkpoint 示例：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_lora_finetune \
  --policy.dir /path/to/Dobot-PI05-Finetune/checkpoints/pi05_atom_lora_finetune/<exp_name>/<step> \
  --port 8000
```

如果 checkpoint 没有内置 assets，确保 server 进程能访问：

```text
assets/pi05_atom_finetune/atom
assets/pi05_atom_lora_finetune/atom
```

### 10.3 调试记录和诊断

记录 policy 输入输出：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_finetune \
  --policy.dir /path/to/checkpoint/<step> \
  --port 8000 \
  --record
```

开启 policy diagnostics：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_finetune \
  --policy.dir /path/to/checkpoint/<step> \
  --port 8000 \
  --debug-policy-diagnostics \
  --debug-policy-interval 20
```

---

## 11. Atom Real Client 推理

### 11.1 推理入口

Atom real client：

```text
Dobot-PI05-Finetune/examples/atom_real/main.py
```

运行时会：

1. 连接 websocket policy server。
2. 读取 server metadata，包括可选 `reset_pose`。
3. 创建 `AtomRealEnvironment`。
4. 通过 `ActionChunkBroker` 获取 action chunk。
5. 按 `control_hz` 执行动作。

### 11.2 使用 UVC/OpenCV 顶部相机

如果顶部相机是 `/dev/videoX`：

```bash
cd /path/to/Dobot-PI05-Finetune

python -m examples.atom_real.main \
  --host <policy_server_ip> \
  --port 8000 \
  --prompt "pick and place" \
  --camera-top-id <top_video_index> \
  --camera-top-width 1280 \
  --camera-top-height 720 \
  --camera-top-fps 60 \
  --camera-left-wrist-serial <left_wrist_serial> \
  --camera-right-wrist-serial <right_wrist_serial> \
  --control-hz 20 \
  --action-horizon 25 \
  --max-episode-steps 1000
```

示例：

```bash
python -m examples.atom_real.main \
  --host 192.168.1.10 \
  --port 8000 \
  --prompt "pick and place" \
  --camera-top-id 0 \
  --camera-left-wrist-serial 1234567890 \
  --camera-right-wrist-serial 2345678901
```

### 11.3 使用 RealSense 顶部相机

如果顶部相机也是 RealSense，省略 `--camera-top-id`，传入 `--camera-top-serial`：

```bash
python -m examples.atom_real.main \
  --host <policy_server_ip> \
  --port 8000 \
  --prompt "pick and place" \
  --camera-top-serial <top_camera_serial> \
  --camera-left-wrist-serial <left_wrist_serial> \
  --camera-right-wrist-serial <right_wrist_serial> \
  --control-hz 20 \
  --action-horizon 25
```

### 11.4 关键参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--action-horizon` | `25` | 每次从 policy 获取的 action chunk 长度。 |
| `--control-hz` | `20.0` | client 控制频率。首次真机建议先降到 5 到 10。 |
| `--num-episodes` | `1` | 运行 episode 数量。 |
| `--max-episode-steps` | `1000` | 单条 episode 最大步数。 |
| `--render-height` / `--render-width` | `224` / `224` | 发送给 policy 的图像尺寸。 |
| `--max-joint-delta` | `0.17` | 手臂关节单步跳变阈值，超过则平滑过渡。 |
| `--ramp-step` | `0.01` | 平滑过渡每步参考步长。 |
| `--ramp-max-steps` | `100` | 单次平滑过渡最大步数。 |
| `--enable-upper-control-on-connect` | `True` | client 连接后自动切入上肢控制。 |
| `--disable-upper-control-on-close` | `True` | client 退出时自动关闭上肢控制。 |

### 11.5 AtomRealEnvironment 安全逻辑

`examples/atom_real/env.py` 包含以下保护：

1. 连接时等待 Atom 上肢、手部和主状态 DDS 消息就绪。
2. 检查 `main_nodes_state` 中的关节、伺服、EtherCAT/CAN 错误状态。
3. 推理 action 必须是 28 维且无 NaN/Inf。
4. 对手臂关节维度做跳变检测，超过 `max_joint_delta` 时执行平滑过渡。
5. 退出时释放相机，并可自动关闭上肢控制。

首次真机验证建议：

1. 空场景、低风险姿态下验证。
2. 设置 `--control-hz 5` 或 `--control-hz 10`。
3. 设置较小 `--max-episode-steps`，例如 100。
4. 手保持在急停附近。
5. 先确认 action 无明显跳变，再放入任务物体。

---

## 12. 推理成功标准

最低成功标准：

1. policy server 能启动，并输出 host/ip 日志。
2. Atom client 能连接 server 并读取 metadata。
3. client observation 包含 28 维 `observation.state`。
4. client observation 至少包含 `observation.images.top`，正式任务建议同时包含左右腕图像。
5. policy 返回 `actions`，每步 action 是 28 维且无 NaN/Inf。
6. Atom 上肢、灵巧手、头部动作方向与训练数据约定一致。
7. 动作平滑，无异常大幅跳变。
8. `prompt` 与训练数据中的 `task` 语义一致。

任务成功标准：

1. 固定初始分布下，机器人能完成目标操作。
2. 连续多次运行成功率达到项目要求。
3. 失败样本可被归因到数据分布、相机遮挡、动作延迟、模型能力或硬件异常等明确类别。

---

## 13. 常见问题排查

### 13.1 找不到 Atom 训练配置

现象：

```text
Unknown config: pi05_atom_finetune
```

处理：

```bash
uv run python -c "from openpi.training import config; print([c.name for c in config._CONFIGS if 'atom' in c.name])"
```

应包含：

```text
pi05_atom
pi05_atom_finetune
pi05_atom_lora_finetune
pi05_atom_lora_r64_finetune
```

如果缺失，说明当前代码不是本文对应版本。

### 13.2 Base checkpoint 路径不存在

现象：

```text
FileNotFoundError: ... /home/dobot/gbw/openpi-assets/checkpoints/pi05_base/params
```

处理：

1. 下载或复制 `pi05_base` checkpoint。
2. 修改 `src/openpi/training/config.py` 中 Atom configs 的 `CheckpointWeightLoader` 路径。
3. 或在部署环境中创建正确的 checkpoint 路径。

正式交付不建议保留个人开发机绝对路径。

### 13.3 LeRobot dataset 加载失败

常见原因：

1. `HF_LEROBOT_HOME` 没有指向数据集 cache。
2. `repo_id` 与实际目录不一致。
3. 转换脚本输出不完整，缺少 `meta/info.json` 或 parquet。
4. LeRobot 版本不匹配。
5. camera key 不符合 `observation.images.top/left_wrist/right_wrist`。

排查：

```bash
find ${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot} -maxdepth 4 -type f | grep "my_atom_dataset" | head
```

### 13.4 state/action 维度错误

现象：

```text
Expected state dim >= 28
Expected action length 28
```

处理：

1. 检查 raw `observation/*.pkl` 中 `obs` 和 `action` 是否为 28 维。
2. 检查 HDF5 中 `observations/qpos` 和 `action` 是否为 `(T, 28)`。
3. 确认维度顺序为 `left_arm(7), left_hand(6), right_arm(7), right_hand(6), head(2)`。

### 13.5 三路相机打不开

处理：

1. RealSense 相机检查：

```bash
rs-enumerate-devices
```

2. UVC/OpenCV 顶部相机检查：

```bash
ls -l /dev/video*
```

3. 确认没有其他进程占用相机。
4. 降低相机分辨率或帧率，排查 USB 带宽不足。
5. 确认顶部相机模式：UVC 用 `--camera-top-id`，RealSense 用 `--camera-top-serial`。

### 13.6 CycloneDDS 安装或运行失败

现象：

```text
Failed building wheel for cyclonedds
```

或运行时无法建立 DDS 通信。

处理：

1. 安装 CycloneDDS C 库。
2. 设置：

```bash
export CYCLONEDDS_HOME=/path/to/cyclonedds
export CMAKE_PREFIX_PATH=/path/to/cyclonedds:$CMAKE_PREFIX_PATH
```

3. 重新执行：

```bash
uv sync --group atom-runtime
```

### 13.7 Atom 报警或状态未就绪

现象：

```text
Atom robot state did not become ready in time.
Atom robot reports active alarm state.
```

处理：

1. 确认 Atom 机器人上电、急停释放、主控正常。
2. 清除机器人报警。
3. 确认 DDS 网络配置正确。
4. 确认没有其他程序占用上肢控制。
5. 单独运行 Atom 原厂或既有工具确认上肢状态正常。

### 13.8 推理动作异常

检查顺序：

1. `prompt` 是否与训练任务一致。
2. checkpoint 是否为对应 Atom 数据训练得到。
3. norm stats 是否为同一数据集计算得到。
4. 三路相机视角是否与训练时一致。
5. state/action 维度顺序是否被采集或转换脚本改错。
6. `control_hz` 是否高于实际推理和网络能力。
7. `max_joint_delta` 是否过大或过小。

---

## 14. 关键文件索引

| 文件 | 作用 |
|---|---|
| `README.md` | 项目概览，说明当前仓库包含 Atom / Xtrainer 适配。 |
| `pyproject.toml` | Python、JAX、LeRobot、atom-runtime 依赖版本。 |
| `src/openpi/training/config.py` | `pi05_atom*` 训练和推理配置。 |
| `src/openpi/policies/atom_policy.py` | Atom 28 维状态/动作和三路图像 transform。 |
| `scripts/compute_norm_stats.py` | 计算 state/action normalization statistics。 |
| `scripts/train.py` | JAX 训练入口。 |
| `scripts/train_pytorch.py` | PyTorch 训练入口，本文以 JAX 为主。 |
| `scripts/serve_policy.py` | websocket policy server 入口。 |
| `docs/remote_inference.md` | OpenPI 远程推理说明。 |
| `docs/norm_stats.md` | normalization statistics 说明。 |
| `examples/atom_real/README.md` | Atom 示例简要说明。 |
| `examples/atom_real/convert_raw_to_lerobot_2_1.py` | Atom raw collect_data 转 LeRobot v2.1。 |
| `examples/atom_real/convert_hdf5_to_lerobot_2_1.py` | Atom HDF5 转 LeRobot v2.1。 |
| `examples/atom_real/main.py` | Atom real client 主入口。 |
| `examples/atom_real/env.py` | Atom real environment，相机、状态、动作、安全逻辑。 |
| `examples/atom_real/hardware/atom_upper_control.py` | Atom 上肢和灵巧手控制封装。 |
| `examples/atom_real/hardware/robot_control_dds/` | Atom DDS 控制代码。 |

---

## 15. 最小验收清单

部署完成前逐项确认：

1. `uv sync` 和 `uv pip install -e .` 成功。
2. `pi05_atom`、`pi05_atom_finetune`、`pi05_atom_lora_finetune` 配置可读取。
3. Pi0.5 base checkpoint 路径存在，且 `params` 可加载。
4. Atom raw 或 HDF5 数据满足 28 维 state/action 约定。
5. raw/HDF5 数据成功转换为 LeRobot v2.1。
6. `HF_LEROBOT_HOME` 指向正确数据 cache。
7. norm stats 已写入 `assets/<config_name>/atom`。
8. 全参或 LoRA smoke training 能保存 checkpoint。
9. 正式训练 checkpoint 能被 `scripts/serve_policy.py` 加载。
10. policy server 端口可被机器人控制机访问。
11. 机器人控制机可导入 `openpi_client`、`cv2`、`pyrealsense2`。
12. Atom DDS runtime 可连接，并能读取上肢、手部、主状态消息。
13. 顶部相机和左右腕相机能正常读帧。
14. Atom real client 能收到 server metadata。
15. 推理 observation 包含 28 维 state 和正确图像 key。
16. policy 返回 28 维 action，且无 NaN/Inf。
17. 真机低频、短步数测试动作平滑，无异常跳变。
18. 完整任务验证结果已记录，并保留失败样本用于后续数据迭代。
