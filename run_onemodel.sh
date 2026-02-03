#!/usr/bin/env bash
CONFIG=$1
PORT=$((RANDOM + 10000))
GPUS=$2
WORKDIR=$3

shift 3
EXTRA_ARGS=("$@")


source ~/miniconda3/etc/profile.d/conda.sh 
conda activate onemodel


pip install networkx==2.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install pyarrow
pip install zstandard
pip install casadi
pip install tabulate
pip install motmetrics==1.1.3
pip3 install torch-tb-profiler

# cd /nfs/volume-382-110/shiyukang/dev/dev_onemodel/mmdetection3d/
# =============== Train MultiTask ==============

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
TORCH_DISTRIBUTED_DEBUG=INFO python -m torch.distributed.launch --nproc_per_node=${GPUS} --master_port=$PORT \
	    tools/train.py ${CONFIG}  --launcher pytorch --work-dir ${WORKDIR} ${@:4} --no-validate "${EXTRA_ARGS[@]}"


latest_pth=$(ls -t "${WORKDIR}"/*.pth | head -n 1)
CUDA_VISIBLE_DEVICES=0 python tools/test.py --config ${CONFIG} --checkpoint "$latest_pth"



