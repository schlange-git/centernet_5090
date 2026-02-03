# 多GPU训练性能调试指南

本文档说明如何使用新增的性能调试功能来定位多卡训练效率低的问题。

## 🔍 调试功能说明

### 自动启用的功能

当使用多GPU训练时（`--gpus 0,1,...`），系统会自动启用以下调试功能：

1. **NCCL环境检查**：启动时自动检查并打印NCCL配置
2. **详细时间统计**：记录每个操作的时间（scatter, replicate, forward, gather等）
3. **GPU利用率监控**：定期采样GPU利用率
4. **性能瓶颈诊断**：训练结束时自动诊断潜在问题

### 输出信息

#### 1. 启动时的NCCL信息

训练开始时会自动打印NCCL配置：

```
============================================================
NCCL 环境配置信息
============================================================
  nccl_debug: NOT_SET
  nccl_p2p_disable: 0
  nccl_ib_disable: 1
  nccl_socket_ifname: lo
  nccl_available: True
============================================================

潜在性能问题:
  ⚠️  InfiniBand已禁用，使用TCP通信
  ⚠️  使用loopback接口，可能不是最优配置
```

#### 2. 训练过程中的性能统计（每50个iteration）

```
============================================================
多GPU性能统计 (Iteration 50)
============================================================
  scatter_time        : 平均=  2.34ms, 最大=  5.12ms, 最小=  1.89ms, 样本数=50
  replicate_time      : 平均= 45.23ms, 最大= 48.56ms, 最小= 42.10ms, 样本数=5
  forward_time        : 平均= 125.45ms, 最大= 135.23ms, 最小= 118.90ms, 样本数=50
  backward_time       : 平均= 89.12ms, 最大= 95.34ms, 最小= 85.67ms, 样本数=50
  gather_time         : 平均=  3.45ms, 最大=  6.78ms, 最小=  2.12ms, 样本数=50
  sync_time           : 平均=  0.12ms, 最大=  0.45ms, 最小=  0.05ms, 样本数=50
  data_load_time      : 平均= 15.67ms, 最大= 25.34ms, 最小= 10.12ms, 样本数=50

GPU利用率统计:
  GPU 0: 平均= 85.3%, 最大= 95.2%, 最小= 72.1%
  GPU 1: 平均= 84.7%, 最大= 94.8%, 最小= 71.5%

通信开销占比: 4.6% (scatter+gather vs forward)
============================================================
```

#### 3. 训练结束时的瓶颈诊断

```
============================================================
性能瓶颈诊断
============================================================
发现的问题:
  1. 数据加载较慢: 平均156.7ms
  2. GPU利用率低: 平均45.2%，可能存在数据加载或通信瓶颈
============================================================
```

## 🚀 使用方法

### 基础使用

直接运行多卡训练，调试功能会自动启用：

```bash
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7
```

### 启用NCCL详细调试

如果需要更详细的NCCL信息，设置环境变量：

```bash
export NCCL_DEBUG=INFO
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7
```

### 调整P2P设置

默认情况下，系统会尝试启用P2P以提高性能。如果遇到NCCL错误，可以禁用：

```bash
# 禁用P2P（可能降低性能）
export NCCL_P2P_DISABLE=1
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7

# 启用P2P（推荐，如果GPU支持）
export NCCL_P2P_DISABLE=0
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7
```

## 📊 性能指标说明

### 关键指标

1. **scatter_time**: 数据分发到各GPU的时间
   - 正常值：< 5ms
   - 如果 > 10ms，可能存在通信瓶颈

2. **gather_time**: 从各GPU收集结果的时间
   - 正常值：< 5ms
   - 如果 > 10ms，可能存在通信瓶颈

3. **forward_time**: 前向传播时间
   - 这是实际计算时间，应该随GPU数量减少

4. **通信开销占比**: (scatter + gather) / forward * 100%
   - 正常值：< 10%
   - 如果 > 50%，通信是主要瓶颈

5. **GPU利用率**: GPU实际使用率
   - 正常值：> 80%
   - 如果 < 50%，可能存在数据加载或通信瓶颈

### 效率计算公式

**理论加速比** = GPU数量

**实际加速比** = 单卡时间 / 多卡时间

**效率** = 实际加速比 / 理论加速比 * 100%

例如：
- 单卡：100ms/batch
- 8卡：15ms/batch
- 理论加速：8x
- 实际加速：100/15 = 6.67x
- 效率：6.67/8 * 100% = 83.4%

## 🔧 常见问题诊断

### 问题1: 通信开销过高

**症状**：通信开销占比 > 50%

**可能原因**：
- P2P未启用
- 使用loopback接口
- NCCL配置不当

**解决方法**：
```bash
# 1. 启用P2P
export NCCL_P2P_DISABLE=0

# 2. 使用正确的网络接口（如果有高速网络）
export NCCL_SOCKET_IFNAME=eth0  # 或你的高速网络接口

# 3. 检查GPU拓扑
nvidia-smi topo -m
```

### 问题2: GPU利用率低

**症状**：GPU利用率 < 50%

**可能原因**：
- 数据加载慢
- Batch size太小
- Workers数量不足

**解决方法**：
```bash
# 1. 增加workers
export NUM_WORKERS=32  # 或 GPU数量 * 4-8

# 2. 增加batch size
--batch_size 384  # 8卡时

# 3. 使用SSD存储数据
# 4. 启用pin_memory（代码中已启用）
```

### 问题3: 数据加载慢

**症状**：data_load_time > 100ms

**解决方法**：
```bash
# 1. 增加workers
--num_workers 32

# 2. 使用更快的存储
# 3. 减少数据预处理
# 4. 使用数据预取
```

### 问题4: 模型复制慢

**症状**：replicate_time > 100ms（仅第一个batch）

**说明**：这是正常的，模型只在第一个batch时复制到各GPU。

## 📈 性能优化建议

### 1. NCCL配置优化

```bash
# 推荐配置（如果GPU支持）
export NCCL_P2P_DISABLE=0          # 启用P2P
export NCCL_IB_DISABLE=1           # 如果没有InfiniBand
export NCCL_SOCKET_IFNAME=eth0     # 使用高速网络接口
export NCCL_TIMEOUT=1800           # 超时时间
```

### 2. 数据加载优化

```bash
# 增加workers（建议：GPU数量 * 4-8）
--num_workers 32  # 8卡时

# 确保pin_memory已启用（代码中已启用）
```

### 3. Batch Size优化

确保batch size是GPU数量的整数倍，且每个GPU的batch size足够大：

```bash
# 8卡，每个GPU 48 samples
--batch_size 384 --master_batch 48
```

### 4. 检查GPU拓扑

```bash
nvidia-smi topo -m
```

确保GPU之间的连接是高速的（NVLink或PCIe 3.0+）。

## 🐛 调试技巧

### 1. 对比单卡和多卡性能

```bash
# 单卡
bash run_centernet_single.sh coco_dla_1x 0

# 8卡
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7

# 对比forward_time，应该减少约8倍
```

### 2. 逐步增加GPU数量

```bash
# 1卡
bash run_centernet_multi.sh coco_dla_1x 0

# 2卡
bash run_centernet_multi.sh coco_dla_1x 0,1

# 4卡
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3

# 8卡
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7

# 观察性能变化，找出性能下降的临界点
```

### 3. 启用详细NCCL日志

```bash
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=INFO
bash run_centernet_multi.sh coco_dla_1x 0,1,2,3,4,5,6,7
```

查看是否有NCCL fallback到低效通信方式的警告。

## 📝 性能报告

训练结束后，查看以下文件获取详细性能数据：

1. **性能统计输出**：训练日志中的性能统计
2. **performance.json**：详细的性能数据
3. **训练日志**：`exp/{task}/{exp_id}/logs_*/log.txt`

## 🔗 相关文档

- [RUN_COMMANDS.md](RUN_COMMANDS.md) - 运行命令说明
- [README.md](README.md) - 项目文档

