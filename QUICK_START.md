# CenterNet 快速启动命令

## 🚀 最常用命令

### 单卡训练（4090）

```bash
bash run_centernet_single.sh coco_dla_1x 0
```

### 双卡训练（2x4090）

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1
```

### 四卡训练（4x4090）

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3
```

### 八卡训练（8x4090）

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7
```

## 📝 自定义参数

```bash
# 单卡：自定义batch size和epochs
bash run_centernet_single.sh coco_dla_1x 0 --batch_size 64 --num_epochs 200

# 多卡：自定义batch size
bash run_centernet_multi.sh coco_dla_1x 0,1 --batch_size 128 --master_batch 64
```

## ⚙️ 环境变量配置

```bash
# 设置默认值
export TASK=ctdet
export BATCH_SIZE=96
export CONDA_ENV=centernet

# 然后运行
bash run_centernet_multi.sh coco_dla_1x 0,1
```

## 📋 参数说明

| 参数 | 说明 | 示例 |
|------|------|------|
| `exp_id` | 实验ID | `coco_dla_1x` |
| `gpu_id` (单卡) | GPU编号 | `0` |
| `gpu_list` (多卡) | GPU列表 | `0,1` 或 `0,1,2,3` |
| `--batch_size` | Batch大小 | `96` |
| `--num_epochs` | Epoch数量 | `140` |
| `--lr` | 学习率 | `5e-4` |

## 🔍 查看输出

```bash
# 实时查看训练日志
tail -f exp/ctdet/coco_dla_1x/logs_*/log.txt

# 查看性能数据
cat performance.json | python -m json.tool
```

## 📚 详细文档

- [RUN_COMMANDS.md](RUN_COMMANDS.md) - 完整使用说明
- [README.md](README.md) - 项目文档

