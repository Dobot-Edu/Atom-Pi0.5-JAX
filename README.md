# Deploying Pi0.5 (JAX) on Atom

[中文](README.zh.md) | [English](README.md)

![OS Ubuntu 22.04](https://img.shields.io/badge/OS-Ubuntu%2022.04-E95420?logo=ubuntu&logoColor=white)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![ML JAX](https://img.shields.io/badge/ML-JAX-6850BD)
![LeRobot v2.1](https://img.shields.io/badge/LeRobot-v2.1-AC6100?logo=huggingface&logoColor=white)
![Policy Pi0.5](https://img.shields.io/badge/Policy-Pi0.5-6953B8)

Version V1.0  
Date 2026-06-09  
See [X-Trainer-Pi0.5-JAX](https://github.com/Dobot-Edu/X-Trainer-Pi0.5-JAX) for source code.

---

## 1. Objectives

This guide covers deployment, training and hardware validation on the Atom humanoid using the `Dobot-PI05-Finetune` project.

1. Set up OpenPI and Pi0.5 (JAX) for training and inference.
2. Convert Atom recordings to LeRobot v2.1 for OpenPI.
3. Compute normalization statistics and fine-tune all parameters or use LoRA.
4. Start the OpenPI policy server and run hardware inference with the Atom real client.
5. Troubleshoot and verify deployment.


---

## 2. Architecture

### 2.1 End-to-end workflow

```text
Check Atom hardware and cameras
    -> Record teleoperation as raw collect_data or HDF5 episodes
    -> Convert Atom data to LeRobot v2.1
    -> Load the LeRobot dataset in OpenPI
    -> Compute Atom normalization statistics
    -> Fine-tune Pi0.5 with all parameters or LoRA
    -> Start the policy server
    -> Connect the Atom real client
    -> Validate upper-body DDS control and hardware inference
```

### 2.2 Components

| Module | Location | Role |
|---|---|---|
| OpenPI / Pi0.5 | `Dobot-PI05-Finetune` | JAX model, training configuration, statistics, checkpoints and policy server |
| Atom conversion | `Dobot-PI05-Finetune/examples/atom_real` | Convert raw collect_data or HDF5 to LeRobot v2.1 |
| Inference client | `Dobot-PI05-Finetune/examples/atom_real/main.py` | Connect, read images and robot state and send actions |
| Environment | `Dobot-PI05-Finetune/examples/atom_real/env.py` | Three images, 28 state values, smoothing and DDS control |
| DDS control | `Dobot-PI05-Finetune/examples/atom_real/hardware` | Built-in upper-body and dexterous hand control |

### 2.3 Data contract

| Field | Shape | Meaning |
|---|---:|---|
| `observation.state` | `(28,)` | Atom state ordered as `left_arm(7), left_hand(6), right_arm(7), right_hand(6), head(2)` |
| `action` | `(28,)` | Atom action in exactly the same order as state |
| `observation.images.top` | image | Overhead or global RGB |
| `observation.images.left_wrist` | image | Left wrist RGB, optional but recommended |
| `observation.images.right_wrist` | image | Right wrist RGB, optional but recommended |
| `task` / `prompt` | string | Task description with matching meaning during training and inference |

Atom policy transform

```text
Dobot-PI05-Finetune/src/openpi/policies/atom_policy.py
```

Conventions

1. `AtomInputs` requires at least 28 values in `observation.state`.
2. Camera keys are fixed at `top`, `left_wrist` and `right_wrist`.
3. Inference resizes and pads images to `224x224` and converts to `uint8`.
4. Training uses deltas only for the 14 arm joints. Hand and head actions remain absolute.

---

## 3. Prerequisites

### 3.1 Hardware

| Hardware | Count | Purpose |
|---|---:|---|
| Dobot Atom humanoid | 1 | Upper body, hands and head |
| Overhead or global camera | 1 | `observation.images.top` via UVC/OpenCV or RealSense |
| Left wrist RealSense | 1 | `observation.images.left_wrist` |
| Right wrist RealSense | 1 | `observation.images.right_wrist` |
| GPU server | 1 | Training and policy inference |
| Control host | 1 | Cameras, Atom DDS and real client |

### 3.2 Recommended system

| Component | Recommendation |
|---|---|
| OS | Ubuntu 22.04。 |
| Python | Python 3.11。 |
| GPU | Start with RTX 4090 class for LoRA. For full tuning use A100 80 GB, H100 or multi-GPU FSDP. |
| CUDA/JAX | Pinned to `jax[cuda12]==0.5.3` |
| Dependency management | Use `uv` |
| Robot runtime | Atom DDS required. `cyclonedds` is installed only with the `atom-runtime` dependency group |

### 3.3 Networking

Remote inference is recommended.

```text
GPU host runs policy server at 0.0.0.0:8000 by default
Robot host runs examples.atom_real.main over WebSocket
```

Verify that the control host can reach the server port.

```bash
ping <policy_server_ip>
nc -vz <policy_server_ip> 8000
```

If a firewall is present, allow access from the control host to the policy port, default `8000`.

---

## 4. Installation

### 4.1 OpenPI and Pi0.5

On the training or policy host, run the following.

```bash
cd /path/to/Dobot-PI05-Finetune
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

Key dependencies in `pyproject.toml`

```text
Python >= 3.11
jax[cuda12] == 0.5.3
flax == 0.10.2
orbax-checkpoint == 0.11.13
torch == 2.7.1
transformers == 4.53.2
lerobot git rev = 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
```

Notes

1. The `lerobot` version is pinned in `pyproject.toml`. Avoid arbitrary upgrades.
2. Downloading the base checkpoint from `gs://openpi-assets` requires Google Cloud Storage connectivity.
3. Offline, download `openpi-assets/checkpoints/pi05_base` beforehand and set the training `weight_loader` path locally.

Verify that the Atom configuration loads.

```bash
uv run python -c "from openpi.training import config; [print(n, '->', config.get_config(n).name) for n in ['pi05_atom', 'pi05_atom_finetune', 'pi05_atom_lora_finetune', 'pi05_atom_lora_r64_finetune']]"
```

### 4.2 Atom runtime

On the control host, run the following.

```bash
cd /path/to/Dobot-PI05-Finetune
uv sync --group atom-runtime
uv pip install -r examples/atom_real/requirements.txt
```

`examples/atom_real/requirements.txt` includes these packages.

```text
openpi-client
numpy
opencv-python
tyro
pyrealsense2
h5py
Pillow
```

`atom-runtime` adds the following.

```text
cyclonedds==0.10.5
```

If `cyclonedds` fails to install, check for a missing CycloneDDS C library.

1. Install the system CycloneDDS library.
2. Point `CYCLONEDDS_HOME` or `CMAKE_PREFIX_PATH` to the installation prefix.
3. Repeat `uv sync --group atom-runtime`.

### 4.3 Minimal import tests

Training host

```bash
uv run python -c "import jax; from openpi.training import config; print(jax.devices()); print(config.get_config('pi05_atom').name)"
```

Control host

```bash
uv run python -c "import cv2, numpy, tyro; from openpi_client import websocket_client_policy; print('atom runtime deps ok')"
```

---

## 5. Atom recording requirements

This repository lacks a complete teleoperation recorder. Provide one of these two input formats.

1. Raw `collect_data` episode folders.
2. `.hdf5` or `.h5` episode files.

Existing Atom tools are suitable if their output matches the following structures.

### 5.1 Raw collect_data

Supported layout

```text
collect_data/
  <episode_id>/
    top_left/*.jpg
    top_right/*.jpg
    wrist_left/*.jpg
    wrist_right/*.jpg
    observation/*.pkl
```

Each `observation/*.pkl` needs at least these entries.

```python
{
    "obs": np.ndarray,     # shape: (28,)
    "action": np.ndarray,  # shape: (28,)
}
```

Field mapping

| Raw field | LeRobot field |
|---|---|
| `top_left` or `top_right` | `observation.images.top` |
| `wrist_left` | `observation.images.left_wrist` |
| `wrist_right` | `observation.images.right_wrist` |
| `obs` | `observation.state` |
| `action` | `action` |

### 5.2 HDF5

Supported HDF5 layout

```text
episode_xxx.hdf5
  action                         (T, 28)
  observations/qpos              (T, 28)
  observations/images/top_left   (T, Nbytes)
  observations/images/wrist_left (T, Nbytes)
  observations/images/wrist_right(T, Nbytes)
```

The converter extracts a temporary raw layout and reuses the raw conversion path.

### 5.3 Data quality

Before a full run, check the following.

1. Record 2–5 short episodes for a smoke test.
2. Align `observation` and overhead and wrist image counts within each episode.
3. `obs` and `action` must have 28 finite values each, without NaN or Inf.
4. Keep objects, hands and targets visible across overhead and wrist views.
5. Use consistent task wording such as `pick and place` throughout conversion, training and inference.

Count episodes.

```bash
find /path/to/collect_data -maxdepth 1 -mindepth 1 -type d | wc -l
```

Count frames in one episode.

```bash
find /path/to/collect_data/<episode_id>/observation -name "*.pkl" | wc -l
find /path/to/collect_data/<episode_id>/top_left -name "*.jpg" | wc -l
find /path/to/collect_data/<episode_id>/wrist_left -name "*.jpg" | wc -l
find /path/to/collect_data/<episode_id>/wrist_right -name "*.jpg" | wc -l
```

---

## 6. Convert raw or HDF5 to LeRobot v2.1

### 6.1 Why convert

OpenPI uses a LeRobot dataset loader. `scripts/train.py` cannot reliably read native Atom directories or HDF5 directly. Convert to LeRobot v2.1 first.

```text
Atom raw/HDF5
    -> LeRobot v2.1 dataset
    -> LeRobotAtomDataConfig
    -> AtomInputs / AtomOutputs
    -> Pi0.5 training batch
```

### 6.2 Raw collect_data conversion

Recommended command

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

If `top_right` provides a better overhead view, use the following.

```bash
uv run examples/atom_real/convert_raw_to_lerobot_2_1.py \
  --raw_root /path/to/collect_data \
  --output_root /path/to/lerobot_atom_v21 \
  --repo_id your_hf_username/my_atom_dataset \
  --task "pick and place" \
  --top_camera top_right \
  --overwrite_output
```

Quick test without video encoding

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

Common options

| Option | Default | Purpose |
|---|---|---|
| `--top_camera` | `top_left` | Select `top_left` or `top_right` and export as `observation.images.top` |
| `--use_videos` / `--no_videos` | `--use_videos` | Use video for production training and `--no_videos` for debugging |
| `--vcodec` | `h264` | Choose `h264`, `hevc` or `libsvtav1` |
| `--skip_first_frames` | `0` | Skip initial frames |
| `--min_frames` | `10` | Skip episodes shorter than this |
| `--skip_bad_frames` | true | Skip bad frames. Use `--fail_on_bad_frames` for strict debugging |

### 6.3 HDF5 conversion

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

HDF5 conversion uses only `top_left` for the overhead view. If the main view differs from `top_left`, reorganize the fields or use raw conversion.

### 6.4 LeRobot output

Typical dataset root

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

For training, place output in the Hugging Face LeRobot cache and point `HF_LEROBOT_HOME` there.

```bash
export HF_LEROBOT_HOME=/path/to/lerobot_cache
```

Example

```text
$HF_LEROBOT_HOME/your_hf_username/my_atom_dataset/
```

---

## 7. Compute Atom normalization statistics

### 7.1 Purpose

Pi0.5 normalizes proprioceptive state and action. Compute task statistics for each new dataset. Training and inference must use the same statistics.

Script

```text
Dobot-PI05-Finetune/scripts/compute_norm_stats.py
```

Computed fields

```text
state
actions
```

Output location

```text
assets/<config_name>/<asset_id>/
```

### 7.2 Commands

Test on a small frame subset first.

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

Full calculation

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

Expected output

```text
Writing stats to: /path/to/Dobot-PI05-Finetune/assets/pi05_atom_finetune/atom
```

### 7.3 Checks

1. `--data.repo-id` must match dataset `repo_id`.
2. Keep `--data.assets.asset-id atom` consistent with training and inference.
3. Set `HF_HUB_OFFLINE=1` to use a populated local cache without accessing the Hub.
4. For NaN or Inf, check raw `obs` and `action` first.

---

## 8. Full Pi0.5 fine-tuning

### 8.1 When to use it

Full fine-tuning updates the model backbone. Consider it under the following conditions.

1. Sufficient GPU memory or multiple GPUs.
2. Atom task distribution differs substantially from pretraining.
3. Enough data to optimize task performance.

With one RTX 4090 class GPU, try LoRA first.

### 8.2 Key settings

Full training configuration name

```text
pi05_atom_finetune
```

Current settings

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

In `config.py`, `weight_loader` contains an absolute development path. Verify it exists or replace it with a local pi05 base checkpoint before deployment.

```text
/path/to/openpi-assets/checkpoints/pi05_base/params
```

An accessible remote path also works.

### 8.3 Smoke training

Run 50–100 steps first to verify data, statistics, checkpoints and memory.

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

### 8.4 Full run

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

For out-of-memory errors, try in order.

1. Reduce `--batch-size`.
2. Reduce `--num-workers`.
3. Set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`.
4. Use multiple GPUs and configure `--fsdp-devices`.
5. Switch to LoRA.

### 8.5 Checkpoints

Default directory

```text
checkpoints/<config_name>/<exp_name>/<step>/
```

Example

```text
checkpoints/pi05_atom_finetune/atom_full_pick_place_20260609/20000/
```

Verify that the checkpoint can locate Atom statistics.

```text
assets/pi05_atom_finetune/atom/
```

Alternatively, include equivalent `assets/atom` in the checkpoint.

---

## 9. Pi0.5 LoRA fine-tuning

### 9.1 When to use it

LoRA supports rapid adaptation with limited memory. The configuration performs these steps.

1. Initialize from Pi0.5 base weights.
2. Use LoRA variants in Gemma and action expert layers.
3. Freeze non-LoRA weights and train only adapters.
4. Disable EMA to reduce training state.

### 9.2 Configuration names

| Configuration | Features | Recommendation |
|---|---|---|
| `pi05_atom_lora_finetune` | Default rank and lower memory usage | Start here |
| `pi05_atom_lora_r64_finetune` | Higher-capacity r64 | Try after the baseline works |

Current defaults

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

### 9.4 Full LoRA run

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

r64 example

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

### 9.5 Check LoRA settings

```bash
uv run python -c "from openpi.training import config; cfg=config.get_config('pi05_atom_lora_finetune'); print(cfg.name); print(cfg.model); print(cfg.freeze_filter); print(cfg.ema_decay)"
```

Confirm the following.

1. `model` uses `gemma_2b_lora` and `gemma_300m_lora`.
2. `freeze_filter` freezes non-LoRA parameters.
3. `ema_decay=None`。
4. `repo_id` and `asset_id` reference the current Atom data and statistics.

---

## 10. Deploy the policy server

### 10.1 Base smoke test

Launch the default Atom policy on the GPU server.

```bash
cd /path/to/Dobot-PI05-Finetune

uv run scripts/serve_policy.py \
  --env ATOM \
  --port 8000
```

Equivalent checkpoint command

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom \
  --policy.dir openpi-assets/checkpoints/pi05_base \
  --port 8000
```

In `scripts/serve_policy.py`, the default Atom checkpoint is shown below.

```text
config = pi05_atom
dir    = openpi-assets/checkpoints/pi05_base
```

### 10.2 Load a trained Atom checkpoint

Full checkpoint example

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_finetune \
  --policy.dir /path/to/Dobot-PI05-Finetune/checkpoints/pi05_atom_finetune/<exp_name>/<step> \
  --port 8000
```

LoRA checkpoint example

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_lora_finetune \
  --policy.dir /path/to/Dobot-PI05-Finetune/checkpoints/pi05_atom_lora_finetune/<exp_name>/<step> \
  --port 8000
```

For checkpoints without assets, ensure the server can access the following path.

```text
assets/pi05_atom_finetune/atom
assets/pi05_atom_lora_finetune/atom
```

### 10.3 Recording and diagnostics

Record policy inputs and outputs.

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_finetune \
  --policy.dir /path/to/checkpoint/<step> \
  --port 8000 \
  --record
```

Enable diagnostics.

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_atom_finetune \
  --policy.dir /path/to/checkpoint/<step> \
  --port 8000 \
  --debug-policy-diagnostics \
  --debug-policy-interval 20
```

---

## 11. Atom real client inference

### 11.1 Entry point

Atom real client：

```text
Dobot-PI05-Finetune/examples/atom_real/main.py
```

At runtime the client performs these steps.

1. Connect to the WebSocket policy server.
2. Read server metadata including optional `reset_pose`.
3. Create `AtomRealEnvironment`.
4. Request action chunks via `ActionChunkBroker`.
5. Execute actions according to `control_hz`.

### 11.2 UVC/OpenCV overhead camera

For overhead device `/dev/videoX`, use the following.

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

Example

```bash
python -m examples.atom_real.main \
  --host 192.168.1.10 \
  --port 8000 \
  --prompt "pick and place" \
  --camera-top-id 0 \
  --camera-left-wrist-serial 1234567890 \
  --camera-right-wrist-serial 2345678901
```

### 11.3 RealSense overhead camera

For RealSense omit `--camera-top-id` and provide `--camera-top-serial`.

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

### 11.4 Key options

| Option | Default | Purpose |
|---|---:|---|
| `--action-horizon` | `25` | Number of actions per policy request |
| `--control-hz` | `20.0` | Client control frequency. Start at 5–10 on hardware |
| `--num-episodes` | `1` | Episode count |
| `--max-episode-steps` | `1000` | Maximum steps per episode |
| `--render-height` / `--render-width` | `224` / `224` | Image size sent to the policy |
| `--max-joint-delta` | `0.17` | Arm joint jump threshold for smoothing |
| `--ramp-step` | `0.01` | Reference increment during smoothing |
| `--ramp-max-steps` | `100` | Maximum steps per transition |
| `--enable-upper-control-on-connect` | `True` | Automatically enable upper-body control on connection |
| `--disable-upper-control-on-close` | `True` | Automatically disable upper-body control on exit |

### 11.5 AtomRealEnvironment safeguards

`examples/atom_real/env.py` applies these checks.

1. Wait for upper-body, hand and main-state DDS messages at connection.
2. Check `main_nodes_state` for joint, servo and EtherCAT/CAN faults.
3. Require exactly 28 finite action values.
4. Smooth arm jumps exceeding `max_joint_delta`.
5. Release cameras on exit and optionally disable upper-body control.

For the first hardware run, follow these precautions.

1. Use an empty scene and a low-risk pose.
2. Set `--control-hz 5` or `--control-hz 10`.
3. Use a small `--max-episode-steps` such as 100.
4. Keep a hand near the emergency stop.
5. Verify actions have no large jumps before adding objects.

---

## 12. Success criteria

Minimum checks

1. The server starts and logs host/IP.
2. The Atom client connects and reads metadata.
3. Client observations include 28-dimensional `observation.state`.
4. Include at least `observation.images.top` and preferably both wrist views.
5. The policy returns `actions` with 28 finite action values per step.
6. Arm, hand and head motion directions match training.
7. Movement is smooth without large jumps.
8. `prompt` agrees in meaning with training `task`.

Task-level checks

1. The robot completes the operation from the specified initial distribution.
2. Repeated trials meet the project's success target.
3. Failures can be classified by data distribution, occlusion, latency, model limitations or hardware faults.

---

## 13. Troubleshooting

### 13.1 Missing Atom training configuration

Symptom

```text
Unknown config: pi05_atom_finetune
```

Resolution

```bash
uv run python -c "from openpi.training import config; print([c.name for c in config._CONFIGS if 'atom' in c.name])"
```

Expected entries

```text
pi05_atom
pi05_atom_finetune
pi05_atom_lora_finetune
pi05_atom_lora_r64_finetune
```

Missing entries indicate a different code revision.

### 13.2 Missing base checkpoint

Symptom

```text
FileNotFoundError: ... /home/dobot/gbw/openpi-assets/checkpoints/pi05_base/params
```

Resolution

1. Download or copy the `pi05_base` checkpoint.
2. In `src/openpi/training/config.py` update the Atom configurations' `CheckpointWeightLoader` path.
3. Alternatively create the expected checkpoint path on the host.

Remove machine-specific absolute paths before delivery.

### 13.3 LeRobot dataset fails to load

Likely causes

1. `HF_LEROBOT_HOME` does not point to the cache.
2. `repo_id` differs from the directory.
3. Incomplete conversion with missing `meta/info.json` or parquet.
4. Incompatible LeRobot version.
5. Camera keys differ from `observation.images.top/left_wrist/right_wrist`.

Check with the following command.

```bash
find ${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot} -maxdepth 4 -type f | grep "my_atom_dataset" | head
```

### 13.4 State or action shape mismatch

Symptom

```text
Expected state dim >= 28
Expected action length 28
```

Resolution

1. In raw `observation/*.pkl` check that `obs` and `action` have 28 dimensions.
2. Verify HDF5 `observations/qpos` and `action` have shape `(T, 28)`.
3. Check ordering against `left_arm(7), left_hand(6), right_arm(7), right_hand(6), head(2)`.

### 13.5 Camera startup fails

Resolution

1. Check RealSense cameras.

```bash
rs-enumerate-devices
```

2. Check UVC/OpenCV overhead input.

```bash
ls -l /dev/video*
```

3. Close other camera clients.
4. Lower resolution or frame rate to check USB bandwidth.
5. Use `--camera-top-id` for UVC or `--camera-top-serial` for RealSense.

### 13.6 CycloneDDS installation or runtime failure

Symptom

```text
Failed building wheel for cyclonedds
```

DDS may also fail to connect at runtime.

Resolution

1. Install the CycloneDDS C library.
2. Set the following.

```bash
export CYCLONEDDS_HOME=/path/to/cyclonedds
export CMAKE_PREFIX_PATH=/path/to/cyclonedds:$CMAKE_PREFIX_PATH
```

3. Retry installation.

```bash
uv sync --group atom-runtime
```

### 13.7 Atom alarm or state unavailable

Symptom

```text
Atom robot state did not become ready in time.
Atom robot reports active alarm state.
```

Resolution

1. Verify power, released emergency stop and normal controller operation.
2. Resolve and clear alarms.
3. Check DDS network settings.
4. Release upper-body control in other applications.
5. Verify upper-body status independently with existing Atom tools.

### 13.8 Unexpected motion

Check in order.

1. Does `prompt` match the training task?
2. Was the checkpoint trained on the intended Atom data?
3. Did statistics come from the same dataset?
4. Do all three viewpoints match training?
5. Did recording or conversion reorder state or action values?
6. Does `control_hz` exceed inference or network capacity?
7. Is `max_joint_delta` too large or small?

---

## 14. File reference

| File | Purpose |
|---|---|
| `README.md` | Project overview and Atom and Xtrainer adaptations |
| `pyproject.toml` | Python, JAX, LeRobot and atom-runtime versions |
| `src/openpi/training/config.py` | `pi05_atom*` training and inference configuration |
| `src/openpi/policies/atom_policy.py` | 28-dimensional state and action and three-image transform |
| `scripts/compute_norm_stats.py` | Normalization statistics for state and action |
| `scripts/train.py` | JAX training |
| `scripts/train_pytorch.py` | PyTorch training. This guide uses JAX |
| `scripts/serve_policy.py` | WebSocket policy server |
| `docs/remote_inference.md` | OpenPI remote inference guide |
| `docs/norm_stats.md` | Normalization guide |
| `examples/atom_real/README.md` | Atom example notes |
| `examples/atom_real/convert_raw_to_lerobot_2_1.py` | Raw Atom collect_data to LeRobot v2.1 |
| `examples/atom_real/convert_hdf5_to_lerobot_2_1.py` | Atom HDF5 to LeRobot v2.1 |
| `examples/atom_real/main.py` | Atom hardware client |
| `examples/atom_real/env.py` | Cameras, state, actions and safety logic |
| `examples/atom_real/hardware/atom_upper_control.py` | Upper-body and hand control wrapper |
| `examples/atom_real/hardware/robot_control_dds/` | Atom DDS control |

---

## 15. Acceptance checklist

Verify each item before deployment.

1. `uv sync` and `uv pip install -e .` complete successfully.
2. Configurations `pi05_atom`, `pi05_atom_finetune` and `pi05_atom_lora_finetune` load.
3. Base checkpoint exists and `params` loads.
4. Raw or HDF5 data meets the 28-dimensional contract.
5. Conversion to LeRobot v2.1 succeeds.
6. `HF_LEROBOT_HOME` points to the correct cache.
7. Statistics exist under `assets/<config_name>/atom`.
8. A short full or LoRA run saves a checkpoint.
9. `scripts/serve_policy.py` loads the final checkpoint.
10. The control host reaches the policy server port.
11. The control host imports `openpi_client`, `cv2` and `pyrealsense2`.
12. Atom DDS connects and receives upper-body, hand and main-state messages.
13. All three cameras deliver frames.
14. The client receives metadata.
15. Observations contain the 28-dimensional state and correct image keys.
16. Each action contains 28 finite values.
17. A short low-frequency hardware test runs smoothly.
18. Record task results and keep failed trials for future data improvements.
