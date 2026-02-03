# CenterNet 运行命令指南

本文档提供 CenterNet 训练脚本的使用方法和运行命令示例。

## 📋 脚本说明

### 1. `run_centernet_single.sh` - 单卡训练
适用于单GPU训练场景。

### 2. `run_centernet_multi.sh` - 多卡训练
适用于多GPU训练场景，自动设置NCCL环境变量。

## 🚀 快速开始

### 单卡训练

```bash
# 基础用法
bash run_centernet_single.sh coco_dla_1x 0

# 指定工作目录
bash run_centernet_single.sh coco_dla_1x 0 /path/to/workdir

# 自定义参数
bash run_centernet_single.sh coco_dla_1x 0 --batch_size 64 --num_epochs 200
```

### 多卡训练

```bash
# 双卡训练
bash run_centernet_multi.sh coco_dla_1x 0,1

# 四卡训练
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3

# 八卡训练
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7

# 指定工作目录和额外参数
bash run_centernet_multi.sh coco_dla_1x 0,1 /path/to/workdir --batch_size 128 --lr 1e-3
```

## 📝 详细用法

### 参数说明

#### 必需参数
- `exp_id`: 实验ID，用于保存模型和日志
- `gpu_id` (单卡) 或 `gpu_list` (多卡): GPU ID或GPU列表

#### 可选参数
- `workdir`: 工作目录（默认：`exp/{task}/{exp_id}`）
- `EXTRA_ARGS`: 额外的训练参数

### 环境变量配置

可以通过环境变量设置默认值：

```bash
# 任务类型
export TASK=ctdet  # 或 multi_pose, ddd

# 训练参数
export BATCH_SIZE=96
export MASTER_BATCH=48
export LR=5e-4
export NUM_WORKERS=16
export NUM_EPOCHS=140
export LR_STEP=90,120

# Conda环境
export CONDA_ENV=centernet

# 项目根目录
export CENTERNET_ROOT=/path/to/CenterNet
```

## 💡 使用示例

### 示例1: 单卡基础训练

```bash
# 使用默认配置训练
bash run_centernet_single.sh coco_dla_1x 0
```

**等价于**：
```bash
cd src
python main.py ctdet \
    --exp_id coco_dla_1x \
    --batch_size 48 \
    --master_batch 48 \
    --lr 5e-4 \
    --gpus 0 \
    --num_workers 8 \
    --num_epochs 140 \
    --lr_step 90,120
```

### 示例2: 单卡自定义参数

```bash
bash run_centernet_single.sh coco_dla_1x 0 \
    --batch_size 64 \
    --num_epochs 200 \
    --lr 1e-3 \
    --lr_step 150,180
```

### 示例3: 双卡训练（4090）

```bash
# 使用默认配置
bash run_centernet_multi.sh coco_dla_1x 0,1

# 自定义batch size
bash run_centernet_multi.sh coco_dla_1x 0,1 \
    --batch_size 128 \
    --master_batch 64
```

### 示例4: 四卡训练

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3 \
    --batch_size 192 \
    --master_batch 48 \
    --num_workers 32
```

### 示例5: 八卡训练

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7 \
    --batch_size 384 \
    --master_batch 48 \
    --num_workers 64
```

### 示例6: 不同任务类型

```bash
# 目标检测
export TASK=ctdet
bash run_centernet_multi.sh coco_dla_1x 0,1

# 姿态估计
export TASK=multi_pose
bash run_centernet_multi.sh coco_pose_1x 0,1

# 3D检测
export TASK=ddd
bash run_centernet_multi.sh kitti_3d 0,1
```

### 示例7: 从检查点恢复训练

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1 \
    --resume \
    --load_model exp/ctdet/coco_dla_1x/model_last.pth
```

### 示例8: 使用预训练模型

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1 \
    --load_model ../models/ctdet_coco_dla_2x.pth
```

## 🔧 配置调整

### 修改Conda环境路径

如果conda不在默认路径，编辑脚本中的conda激活部分：

```bash
# 在脚本中找到这部分，修改为你的conda路径
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    source ~/miniconda3/etc/profile.d/conda.sh
elif [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
fi
```

### 修改Conda环境名称

```bash
# 方法1: 设置环境变量
export CONDA_ENV=my_centernet_env
bash run_centernet_single.sh coco_dla_1x 0

# 方法2: 直接修改脚本
# 在脚本中找到: CONDA_ENV="${CONDA_ENV:-centernet}"
# 修改为: CONDA_ENV="${CONDA_ENV:-your_env_name}"
```

### 安装额外依赖

如果需要安装额外依赖，编辑脚本中的依赖安装部分：

```bash
# 在脚本中找到这部分，取消注释并添加需要的包
pip install networkx==2.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install pyarrow
pip install zstandard
```

## 📊 推荐配置

### 4090单卡配置

```bash
export BATCH_SIZE=48
export NUM_WORKERS=8
bash run_centernet_single.sh coco_dla_1x 0
```

### 4090双卡配置（推荐）

```bash
export BATCH_SIZE=96
export MASTER_BATCH=48
export NUM_WORKERS=16
bash run_centernet_multi.sh coco_dla_1x 0,1
```

### 4090四卡配置

```bash
export BATCH_SIZE=192
export MASTER_BATCH=48
export NUM_WORKERS=32
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3
```

### 4090八卡配置

```bash
export BATCH_SIZE=384
export MASTER_BATCH=48
export NUM_WORKERS=64
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7
```

## 🐳 Docker/镜像使用

如果使用Docker镜像，可以在容器内运行：

```bash
# 进入容器
docker exec -it <container_name> bash

# 或使用镜像运行
docker run --gpus all -it --rm \
    -v /path/to/CenterNet:/workspace/CenterNet \
    -v /path/to/data:/workspace/data \
    your_image:tag \
    bash -c "cd /workspace/CenterNet && bash run_centernet_multi.sh coco_dla_1x 0,1"
```

## 📁 输出文件

训练完成后，文件保存在：

- **模型文件**: `exp/{task}/{exp_id}/model_*.pth`
- **训练日志**: `exp/{task}/{exp_id}/logs_*/log.txt`
- **配置文件**: `exp/{task}/{exp_id}/opt.txt`
- **性能数据**: `performance.json`
- **训练详细日志**: `training_log.json`

## ❓ 常见问题

### Q1: Conda环境未激活

**解决方法**：
1. 检查conda路径是否正确
2. 手动激活环境：`conda activate centernet`
3. 或修改脚本中的conda路径

### Q2: GPU不可见

**解决方法**：
```bash
# 检查GPU
nvidia-smi

# 检查CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Q3: NCCL错误（多卡）

脚本已自动设置NCCL环境变量，如果仍有问题：
```bash
# 启用调试
export NCCL_DEBUG=INFO
bash run_centernet_multi.sh coco_dla_1x 0,1
```

### Q4: 显存不足

减小batch size：
```bash
bash run_centernet_single.sh coco_dla_1x 0 --batch_size 32
```

### Q5: 数据加载慢

增加workers：
```bash
export NUM_WORKERS=32
bash run_centernet_multi.sh coco_dla_1x 0,1
```

## 🔗 相关文档

- [README.md](README.md) - 项目说明
- [readme/GETTING_STARTED.md](readme/GETTING_STARTED.md) - 快速开始
- [readme/INSTALL.md](readme/INSTALL.md) - 安装说明

