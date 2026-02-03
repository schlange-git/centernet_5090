#!/usr/bin/env bash
# CenterNet 单卡训练脚本
# 使用方法: bash run_centernet_single.sh <exp_id> <gpu_id> [额外参数...]

set -e

# ==================== 参数解析 ====================
EXP_ID=$1          # 实验ID
GPU_ID=$2          # GPU ID (如: 0)
WORKDIR=$3         # 工作目录（可选，默认使用exp_id）

shift 3 2>/dev/null || shift 2 2>/dev/null || shift 1 2>/dev/null || shift 0
EXTRA_ARGS=("$@")

# ==================== 默认配置 ====================
TASK="${TASK:-ctdet}"                    # 任务类型: ctdet, multi_pose, ddd
BATCH_SIZE="${BATCH_SIZE:-48}"           # Batch size
LR="${LR:-5e-4}"                         # 学习率
NUM_WORKERS="${NUM_WORKERS:-8}"          # 数据加载线程数
NUM_EPOCHS="${NUM_EPOCHS:-140}"          # Epoch数量
LR_STEP="${LR_STEP:-90,120}"             # 学习率衰减epoch

# 项目根目录（自动检测）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTERNET_ROOT="${CENTERNET_ROOT:-$SCRIPT_DIR}"

# ==================== 环境设置 ====================
# 激活conda环境（根据实际情况修改路径）
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    source ~/miniconda3/etc/profile.d/conda.sh
elif [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then
    source /opt/conda/etc/profile.d/conda.sh
fi

# Conda环境名称（根据实际情况修改）
CONDA_ENV="${CONDA_ENV:-centernet}"
conda activate ${CONDA_ENV}

# ==================== 可选依赖安装 ====================
# 如果需要安装额外依赖，取消下面的注释
# pip install networkx==2.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
# pip install pyarrow
# pip install zstandard
# pip install casadi
# pip install tabulate
# pip install motmetrics==1.1.3

# ==================== 训练 ====================
cd ${CENTERNET_ROOT}/src

echo "========================================"
echo "  CenterNet 单卡训练"
echo "========================================"
echo "实验ID: ${EXP_ID}"
echo "GPU: ${GPU_ID}"
echo "任务: ${TASK}"
echo "Batch Size: ${BATCH_SIZE}"
echo "工作目录: ${WORKDIR:-exp/${TASK}/${EXP_ID}}"
echo "========================================"

# 构建训练命令
TRAIN_CMD="python main.py ${TASK} \
    --exp_id ${EXP_ID} \
    --batch_size ${BATCH_SIZE} \
    --master_batch ${BATCH_SIZE} \
    --lr ${LR} \
    --gpus ${GPU_ID} \
    --num_workers ${NUM_WORKERS} \
    --num_epochs ${NUM_EPOCHS} \
    --lr_step ${LR_STEP}"

# 添加额外参数
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    TRAIN_CMD="${TRAIN_CMD} ${EXTRA_ARGS[@]}"
fi

# 执行训练
echo "执行命令: ${TRAIN_CMD}"
echo ""

eval ${TRAIN_CMD}

echo ""
echo "========================================"
echo "  训练完成！"
echo "========================================"
echo "模型保存在: exp/${TASK}/${EXP_ID}/"
echo "========================================"

# ==================== 可选：自动测试 ====================
# 如果需要训练后自动测试，取消下面的注释
# if [ -n "${WORKDIR}" ]; then
#     MODEL_DIR="${WORKDIR}"
# else
#     MODEL_DIR="exp/${TASK}/${EXP_ID}"
# fi
# 
# latest_pth=$(ls -t "${MODEL_DIR}"/*.pth 2>/dev/null | head -n 1)
# if [ -n "${latest_pth}" ]; then
#     echo "找到最新模型: ${latest_pth}"
#     echo "开始测试..."
#     CUDA_VISIBLE_DEVICES=${GPU_ID} python test.py ${TASK} \
#         --exp_id ${EXP_ID} \
#         --keep_res \
#         --resume
# fi

