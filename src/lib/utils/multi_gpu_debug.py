"""
多GPU训练性能调试工具
用于定位多卡训练效率低的问题，特别是NCCL通信瓶颈
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import time
import torch
import torch.cuda
import subprocess
import os
from collections import defaultdict, deque


class MultiGPUDebugger(object):
    """多GPU训练性能调试器"""
    
    def __init__(self, num_gpus=1, enable_detailed_timing=True):
        self.num_gpus = num_gpus
        self.enable_detailed_timing = enable_detailed_timing
        
        # 时间统计
        self.timing_stats = {
            'scatter_time': deque(maxlen=100),      # 数据分发时间
            'replicate_time': deque(maxlen=100),    # 模型复制时间
            'forward_time': deque(maxlen=100),      # 前向传播时间
            'backward_time': deque(maxlen=100),    # 反向传播时间
            'gather_time': deque(maxlen=100),      # 结果收集时间
            'sync_time': deque(maxlen=100),        # 同步等待时间
            'data_load_time': deque(maxlen=100),   # 数据加载时间
        }
        
        # GPU利用率统计
        self.gpu_util_samples = []
        self.gpu_memory_samples = []
        
        # NCCL信息
        self.nccl_info = {}
        self._check_nccl_environment()
        
        # 创建CUDA事件用于精确计时
        if torch.cuda.is_available():
            self.events = {}
            for i in range(num_gpus):
                self.events[i] = {
                    'start': torch.cuda.Event(enable_timing=True),
                    'end': torch.cuda.Event(enable_timing=True)
                }
    
    def _check_nccl_environment(self):
        """检查NCCL环境变量和配置"""
        self.nccl_info = {
            'nccl_debug': os.environ.get('NCCL_DEBUG', 'NOT_SET'),
            'nccl_p2p_disable': os.environ.get('NCCL_P2P_DISABLE', 'NOT_SET'),
            'nccl_ib_disable': os.environ.get('NCCL_IB_DISABLE', 'NOT_SET'),
            'nccl_socket_ifname': os.environ.get('NCCL_SOCKET_IFNAME', 'NOT_SET'),
            'nccl_timeout': os.environ.get('NCCL_TIMEOUT', 'NOT_SET'),
        }
        
        # 检查NCCL可用性
        # 注意：DataParallel使用NCCL进行通信，但不需要初始化distributed
        # 我们通过检查CUDA和PyTorch版本来判断NCCL是否可用
        try:
            if torch.cuda.is_available():
                # DataParallel内部使用NCCL，如果CUDA可用，NCCL通常也可用
                # 检查是否有NCCL相关的环境变量或库
                self.nccl_info['nccl_available'] = True  # DataParallel会使用NCCL
                self.nccl_info['nccl_note'] = 'DataParallel使用NCCL进行GPU间通信'
            else:
                self.nccl_info['nccl_available'] = False
        except:
            self.nccl_info['nccl_available'] = False
            self.nccl_info['nccl_note'] = '无法确定NCCL状态'
    
    def print_nccl_info(self):
        """打印NCCL配置信息"""
        print("\n" + "="*60)
        print("NCCL 环境配置信息")
        print("="*60)
        for key, value in self.nccl_info.items():
            if key != 'nccl_note':  # note单独处理
                print(f"  {key}: {value}")
        if 'nccl_note' in self.nccl_info:
            print(f"\n  说明: {self.nccl_info['nccl_note']}")
        print("="*60)
        
        # 检查是否有fallback风险
        warnings = []
        if self.nccl_info.get('nccl_p2p_disable') == '1':
            warnings.append("⚠️  P2P已禁用，可能影响多GPU通信效率")
        if self.nccl_info.get('nccl_ib_disable') == '1':
            warnings.append("⚠️  InfiniBand已禁用，使用TCP通信")
        if self.nccl_info.get('nccl_socket_ifname') == 'lo':
            warnings.append("⚠️  使用loopback接口，可能不是最优配置")
        
        if warnings:
            print("\n潜在性能问题:")
            for w in warnings:
                print(f"  {w}")
        print()
    
    def time_scatter(self, func, *args, **kwargs):
        """计时数据分发操作"""
        if not self.enable_detailed_timing:
            return func(*args, **kwargs)
        
        start = time.time()
        result = func(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        self.timing_stats['scatter_time'].append(elapsed)
        return result
    
    def time_replicate(self, func, *args, **kwargs):
        """计时模型复制操作"""
        if not self.enable_detailed_timing:
            return func(*args, **kwargs)
        
        start = time.time()
        result = func(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        self.timing_stats['replicate_time'].append(elapsed)
        return result
    
    def time_gather(self, func, *args, **kwargs):
        """计时结果收集操作"""
        if not self.enable_detailed_timing:
            return func(*args, **kwargs)
        
        start = time.time()
        result = func(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        self.timing_stats['gather_time'].append(elapsed)
        return result
    
    def record_data_load_time(self, elapsed):
        """记录数据加载时间"""
        self.timing_stats['data_load_time'].append(elapsed)
    
    def record_forward_time(self, elapsed):
        """记录前向传播时间"""
        self.timing_stats['forward_time'].append(elapsed)
    
    def record_backward_time(self, elapsed):
        """记录反向传播时间"""
        self.timing_stats['backward_time'].append(elapsed)
    
    def get_gpu_stats(self):
        """获取GPU统计信息"""
        if not torch.cuda.is_available():
            return {}
        
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total', 
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=2
            )
            
            if result.returncode == 0:
                stats = {}
                for line in result.stdout.strip().split('\n'):
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 4:
                        gpu_id = int(parts[0])
                        stats[gpu_id] = {
                            'utilization': float(parts[1]),
                            'memory_used_mb': float(parts[2]),
                            'memory_total_mb': float(parts[3]),
                            'memory_percent': float(parts[2]) / float(parts[3]) * 100
                        }
                return stats
        except Exception as e:
            pass
        
        return {}
    
    def sample_gpu_utilization(self):
        """采样GPU利用率"""
        stats = self.get_gpu_stats()
        if stats:
            self.gpu_util_samples.append(stats)
            # 只保留最近100个样本
            if len(self.gpu_util_samples) > 100:
                self.gpu_util_samples.pop(0)
    
    def print_timing_summary(self, iter_id=None, print_every=10):
        """打印时间统计摘要"""
        if iter_id is not None and iter_id % print_every != 0:
            return
        
        if not any(len(v) > 0 for v in self.timing_stats.values()):
            return
        
        print("\n" + "="*60)
        print(f"多GPU性能统计 (Iteration {iter_id if iter_id else 'N/A'})")
        print("="*60)
        
        # 计算平均时间
        for key, values in self.timing_stats.items():
            if len(values) > 0:
                avg_time = sum(values) / len(values) * 1000  # 转换为ms
                max_time = max(values) * 1000
                min_time = min(values) * 1000
                print(f"  {key:20s}: 平均={avg_time:6.2f}ms, 最大={max_time:6.2f}ms, 最小={min_time:6.2f}ms, 样本数={len(values)}")
        
        # GPU利用率统计
        if self.gpu_util_samples:
            print("\nGPU利用率统计:")
            all_utils = defaultdict(list)
            for sample in self.gpu_util_samples:
                for gpu_id, stats in sample.items():
                    all_utils[gpu_id].append(stats['utilization'])
            
            for gpu_id in sorted(all_utils.keys()):
                utils = all_utils[gpu_id]
                avg_util = sum(utils) / len(utils)
                max_util = max(utils)
                min_util = min(utils)
                print(f"  GPU {gpu_id}: 平均={avg_util:5.1f}%, 最大={max_util:5.1f}%, 最小={min_util:5.1f}%")
        
        # 计算效率指标
        if len(self.timing_stats['forward_time']) > 0 and len(self.timing_stats['scatter_time']) > 0:
            avg_forward = sum(self.timing_stats['forward_time']) / len(self.timing_stats['forward_time'])
            avg_scatter = sum(self.timing_stats['scatter_time']) / len(self.timing_stats['scatter_time'])
            avg_gather = sum(self.timing_stats['gather_time']) / len(self.timing_stats['gather_time']) if self.timing_stats['gather_time'] else 0
            
            overhead_ratio = (avg_scatter + avg_gather) / avg_forward * 100 if avg_forward > 0 else 0
            print(f"\n通信开销占比: {overhead_ratio:.1f}% (scatter+gather vs forward)")
            
            if overhead_ratio > 50:
                print("  ⚠️  警告: 通信开销过高，可能是性能瓶颈！")
        
        print("="*60 + "\n")
    
    def diagnose_bottleneck(self):
        """诊断性能瓶颈"""
        print("\n" + "="*60)
        print("性能瓶颈诊断")
        print("="*60)
        
        issues = []
        
        # 检查数据加载
        if self.timing_stats['data_load_time']:
            avg_data = sum(self.timing_stats['data_load_time']) / len(self.timing_stats['data_load_time'])
            if avg_data > 0.1:  # 超过100ms
                issues.append(f"数据加载较慢: 平均{avg_data*1000:.1f}ms")
        
        # 检查通信开销
        if self.timing_stats['scatter_time'] and self.timing_stats['forward_time']:
            avg_scatter = sum(self.timing_stats['scatter_time']) / len(self.timing_stats['scatter_time'])
            avg_forward = sum(self.timing_stats['forward_time']) / len(self.timing_stats['forward_time'])
            if avg_scatter > avg_forward * 0.3:
                issues.append(f"数据分发开销大: scatter={avg_scatter*1000:.1f}ms vs forward={avg_forward*1000:.1f}ms")
        
        if self.timing_stats['gather_time'] and self.timing_stats['forward_time']:
            avg_gather = sum(self.timing_stats['gather_time']) / len(self.timing_stats['gather_time'])
            avg_forward = sum(self.timing_stats['forward_time']) / len(self.timing_stats['forward_time'])
            if avg_gather > avg_forward * 0.3:
                issues.append(f"结果收集开销大: gather={avg_gather*1000:.1f}ms vs forward={avg_forward*1000:.1f}ms")
        
        # 检查GPU利用率
        if self.gpu_util_samples:
            all_utils = []
            for sample in self.gpu_util_samples:
                for gpu_id, stats in sample.items():
                    all_utils.append(stats['utilization'])
            
            if all_utils:
                avg_util = sum(all_utils) / len(all_utils)
                if avg_util < 50:
                    issues.append(f"GPU利用率低: 平均{avg_util:.1f}%，可能存在数据加载或通信瓶颈")
        
        # 检查模型复制
        if self.timing_stats['replicate_time']:
            avg_replicate = sum(self.timing_stats['replicate_time']) / len(self.timing_stats['replicate_time'])
            if avg_replicate > 0.1:  # 超过100ms
                issues.append(f"模型复制较慢: 平均{avg_replicate*1000:.1f}ms (通常只在第一个batch)")
        
        if issues:
            print("发现的问题:")
            for i, issue in enumerate(issues, 1):
                print(f"  {i}. {issue}")
        else:
            print("未发现明显性能问题")
        
        print("="*60 + "\n")
        
        return issues

