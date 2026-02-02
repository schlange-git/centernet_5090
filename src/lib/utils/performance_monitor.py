from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import json
import time
import platform
import subprocess
import statistics
from datetime import datetime
from collections import defaultdict, deque

import torch
import torch.cuda
import numpy as np

# 尝试导入psutil用于CPU监控
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


class PerformanceMonitor(object):
    """GPU模型训练性能监控器
    
    收集并记录以下维度的性能指标：
    1. 基础环境参数（GPU型号、驱动版本、CUDA版本等）
    2. 模型与输入参数（模型架构、batch_size等）
    3. 运行时性能指标（延迟、吞吐量等）
    4. 系统资源监控指标（GPU利用率、显存占用等）
    5. 稳定性与一致性指标（标准差、P50/P90/P99等）
    """
    
    def __init__(self, opt, model, output_path='/data/CenterNet/performance.json'):
        self.opt = opt
        self.model = model
        self.output_path = output_path
        self.training_log_path = '/data/CenterNet/training_log.json'  # 训练日志单独保存
        
        # 初始化数据结构
        self.performance_data = {
            'metadata': {
                'start_time': datetime.now().isoformat(),
                'output_path': output_path,
                'total_epochs': getattr(opt, 'num_epochs', 140)  # 总epoch数
            },
            'environment': {},
            'model_config': {},
            'runtime_metrics': {
                # 不再保存每个step的详细数据，只保留epoch汇总
            },
            'resource_metrics': {
                'gpu_utilization': [],
                'memory_usage': [],
                'memory_peak': [],
                'temperature': [],
                'power': []
            },
            'stability_metrics': {
                'batch_time_stats': {},
                'throughput_stats': {},
                'latency_percentiles': {}
            },
            'epoch_summaries': []  # 每个epoch的汇总信息
        }
        
        # 运行时数据收集（用于计算epoch汇总，不保存详细step数据）
        self.current_epoch = None
        self.current_epoch_batch_times = []  # 当前epoch的batch时间
        self.current_epoch_data_times = []   # 当前epoch的数据加载时间
        self.current_epoch_forward_times = []
        self.current_epoch_backward_times = []
        self.current_epoch_optimizer_times = []
        self.current_epoch_samples = []      # 当前epoch的batch_size列表
        self.current_epoch_gpu_samples = []
        self.current_epoch_memory_samples = []
        self.current_epoch_temperature_samples = []
        self.current_epoch_power_samples = []
        self.current_epoch_cpu_samples = []  # CPU利用率样本
        
        # 全局计时
        self.training_start_time = None
        self.training_end_time = None
        
        # 训练日志数据（step级别）
        self.training_log_data = {
            'metadata': {
                'start_time': datetime.now().isoformat(),
                'output_path': self.training_log_path
            },
            'steps': []
        }
        
        # 初始化CPU利用率监控（psutil需要先调用一次）
        if PSUTIL_AVAILABLE:
            try:
                psutil.cpu_percent(interval=None)  # 初始化
            except Exception:
                pass
        
        # 收集基础环境信息
        self._collect_environment_info()
        self._collect_model_info()
        
        # 初始化GPU监控
        self._init_gpu_monitoring()
    
    def _collect_environment_info(self):
        """收集基础环境参数"""
        env = self.performance_data['environment']
        
        # Python版本
        env['python_version'] = platform.python_version()
        
        # 操作系统信息
        env['os'] = platform.system()
        env['os_version'] = platform.version()
        env['os_release'] = platform.release()
        env['os_platform'] = platform.platform()
        
        # PyTorch版本
        env['pytorch_version'] = torch.__version__
        
        # CUDA信息
        if torch.cuda.is_available():
            env['cuda_available'] = True
            env['cuda_version'] = torch.version.cuda
            env['cudnn_version'] = torch.backends.cudnn.version()
            env['gpu_count'] = torch.cuda.device_count()
            
            # GPU型号和驱动版本（通过nvidia-smi）
            try:
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    gpu_info = []
                    for line in lines:
                        parts = line.split(', ')
                        if len(parts) >= 2:
                            gpu_info.append({
                                'name': parts[0].strip(),
                                'driver_version': parts[1].strip()
                            })
                    env['gpu_info'] = gpu_info
            except Exception as e:
                env['gpu_info'] = f"Error querying GPU info: {str(e)}"
            
            # 检查是否启用FP16/BF16
            env['fp16_enabled'] = hasattr(self.opt, 'fp16') and getattr(self.opt, 'fp16', False)
            env['bf16_enabled'] = hasattr(self.opt, 'bf16') and getattr(self.opt, 'bf16', False)
            
            # 检查是否启用图优化
            env['torch_compile'] = hasattr(torch, 'compile') and hasattr(self.model, '_compiled')
            env['cudnn_benchmark'] = torch.backends.cudnn.benchmark
        else:
            env['cuda_available'] = False
            env['gpu_count'] = 0
    
    def _collect_model_info(self):
        """收集模型与输入参数"""
        model_cfg = self.performance_data['model_config']
        
        # 模型架构
        model_cfg['architecture'] = getattr(self.opt, 'arch', 'unknown')
        model_cfg['task'] = getattr(self.opt, 'task', 'unknown')
        model_cfg['dataset'] = getattr(self.opt, 'dataset', 'unknown')
        
        # 输入参数
        model_cfg['batch_size'] = getattr(self.opt, 'batch_size', 1)
        model_cfg['input_res'] = getattr(self.opt, 'input_res', -1)
        model_cfg['input_h'] = getattr(self.opt, 'input_h', -1)
        model_cfg['input_w'] = getattr(self.opt, 'input_w', -1)
        model_cfg['num_workers'] = getattr(self.opt, 'num_workers', 0)
        
        # GPU配置
        model_cfg['gpus'] = getattr(self.opt, 'gpus_str', '0')
        model_cfg['device'] = str(getattr(self.opt, 'device', 'cpu'))
        
        # 计算模型参数量
        try:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            model_cfg['total_parameters'] = total_params
            model_cfg['trainable_parameters'] = trainable_params
        except Exception as e:
            model_cfg['parameter_count_error'] = str(e)
        
        # 显存占用（模型本身）
        if torch.cuda.is_available():
            try:
                model_memory = sum(p.numel() * p.element_size() for p in self.model.parameters())
                model_cfg['model_memory_bytes'] = model_memory
                model_cfg['model_memory_mb'] = model_memory / (1024 ** 2)
            except Exception as e:
                model_cfg['model_memory_error'] = str(e)
    
    def _init_gpu_monitoring(self):
        """初始化GPU监控"""
        self.gpu_monitoring_enabled = torch.cuda.is_available()
        if self.gpu_monitoring_enabled:
            # 创建事件用于精确计时
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
    
    def record_batch(self, batch_time, data_time, batch_size, epoch, iter_id, 
                     forward_time=None, backward_time=None, optimizer_time=None,
                     loss_stats=None, num_iters=None, data_time_avg=None, batch_time_avg=None):
        """记录一个batch的性能数据（仅用于计算epoch汇总，不保存详细数据）
        
        Args:
            batch_time: 整个batch的总耗时（秒）
            data_time: 数据加载耗时（秒）
            batch_size: batch大小
            epoch: epoch编号
            iter_id: iteration编号
            forward_time: 前向传播耗时（秒），可选
            backward_time: 反向传播耗时（秒），可选
            optimizer_time: 优化器更新耗时（秒），可选
            loss_stats: 损失统计字典，可选
            num_iters: 当前epoch的总迭代数，可选
        """
        # 如果epoch变化，重置当前epoch的数据
        if self.current_epoch != epoch:
            self.current_epoch = epoch
            self.current_epoch_batch_times = []
            self.current_epoch_data_times = []
            self.current_epoch_forward_times = []
            self.current_epoch_backward_times = []
            self.current_epoch_optimizer_times = []
            self.current_epoch_samples = []
            self.current_epoch_gpu_samples = []
            self.current_epoch_memory_samples = []
            self.current_epoch_temperature_samples = []
            self.current_epoch_power_samples = []
            self.current_epoch_cpu_samples = []
        
        # 只记录用于计算epoch汇总的数据
        self.current_epoch_batch_times.append(batch_time)
        self.current_epoch_data_times.append(data_time)
        if forward_time is not None:
            self.current_epoch_forward_times.append(forward_time)
        if backward_time is not None:
            self.current_epoch_backward_times.append(backward_time)
        if optimizer_time is not None:
            self.current_epoch_optimizer_times.append(optimizer_time)
        self.current_epoch_samples.append(batch_size)
        
        # 收集GPU资源信息（用于epoch汇总）
        if self.gpu_monitoring_enabled:
            gpu_stats = self._get_gpu_stats()
            self.current_epoch_gpu_samples.append(gpu_stats.get('utilization', 0))
            self.current_epoch_memory_samples.append(gpu_stats.get('memory_used_mb', 0))
            self.current_epoch_temperature_samples.append(gpu_stats.get('temperature', 0))
            self.current_epoch_power_samples.append(gpu_stats.get('power_watts', 0))
        
        # 收集CPU利用率信息（非阻塞方式）
        if PSUTIL_AVAILABLE:
            try:
                # 使用非阻塞方式获取CPU利用率（interval=None表示使用上次调用后的差值）
                cpu_percent = psutil.cpu_percent(interval=None)
                # 只记录有效值（>0表示已经初始化过）
                if cpu_percent >= 0:
                    self.current_epoch_cpu_samples.append(cpu_percent)
            except Exception:
                pass
        
        # 记录训练日志（step级别，保存到单独的JSON文件）
        if loss_stats is not None:
            total_epochs = self.performance_data['metadata'].get('total_epochs', 140)
            
            # 处理loss数据
            processed_losses = {}
            for k, v in loss_stats.items():
                if isinstance(v, dict):
                    # 如果已经是字典格式（包含current和average）
                    processed_losses[k] = {
                        'current': float(v.get('current', 0)),
                        'average': float(v.get('average', 0))
                    }
                elif isinstance(v, torch.Tensor):
                    processed_losses[k] = float(v.item() if v.numel() == 1 else v.mean().item())
                else:
                    processed_losses[k] = float(v)
            
            step_log = {
                'epoch': epoch,
                'epoch_progress': f'{epoch}/{total_epochs}',
                'iteration': iter_id,
                'iteration_progress': f'{iter_id}/{num_iters}' if num_iters else f'{iter_id}',
                'batch_size': batch_size,
                'losses': processed_losses,
                'timing': {
                    'data_time': float(data_time),
                    'data_time_avg': float(data_time_avg) if data_time_avg is not None else float(data_time),
                    'batch_time': float(batch_time),
                    'batch_time_avg': float(batch_time_avg) if batch_time_avg is not None else float(batch_time),
                    'net_time': float(batch_time - data_time)
                },
                'timestamp': datetime.now().isoformat()
            }
            
            self.training_log_data['steps'].append(step_log)
            
            # 实时保存训练日志到JSON（每10个step保存一次，减少IO）
            if iter_id % 10 == 0 or iter_id == num_iters - 1:
                try:
                    self._save_training_log()
                except Exception:
                    pass  # 静默失败，不影响训练
    
    def hook_before_training(self):
        """训练开始前的hook"""
        self.training_start_time = time.time()
        self.performance_data['metadata']['training_started'] = datetime.now().isoformat()
        total_epochs = self.performance_data['metadata'].get('total_epochs', 140)
        print(f"性能监控Hook: 训练即将开始 (总epoch数: {total_epochs})")
    
    def hook_after_epoch(self, epoch):
        """每个epoch结束后的hook"""
        # 从当前epoch收集的数据中计算汇总
        if len(self.current_epoch_batch_times) == 0:
            print(f"\n性能监控Hook [Epoch {epoch}]: 没有收集到batch数据，跳过汇总")
            return
        
        # 计算当前epoch的总时间
        total_batch_time = sum(self.current_epoch_batch_times)
        total_data_time = sum(self.current_epoch_data_times)
        total_training_time = total_batch_time - total_data_time
        total_forward_time = sum(self.current_epoch_forward_times) if self.current_epoch_forward_times else 0
        total_backward_time = sum(self.current_epoch_backward_times) if self.current_epoch_backward_times else 0
        total_optimizer_time = sum(self.current_epoch_optimizer_times) if self.current_epoch_optimizer_times else 0
        total_samples = sum(self.current_epoch_samples)
        num_batches = len(self.current_epoch_batch_times)
        
        # 计算平均值和占比
        avg_batch_time = total_batch_time / num_batches if num_batches > 0 else 0
        avg_data_time = total_data_time / num_batches if num_batches > 0 else 0
        avg_training_time = total_training_time / num_batches if num_batches > 0 else 0
        
        data_ratio = (total_data_time / total_batch_time * 100) if total_batch_time > 0 else 0
        training_ratio = (total_training_time / total_batch_time * 100) if total_batch_time > 0 else 0
        forward_ratio = (total_forward_time / total_batch_time * 100) if total_batch_time > 0 and total_forward_time > 0 else 0
        backward_ratio = (total_backward_time / total_batch_time * 100) if total_batch_time > 0 and total_backward_time > 0 else 0
        optimizer_ratio = (total_optimizer_time / total_batch_time * 100) if total_batch_time > 0 and total_optimizer_time > 0 else 0
        
        # 创建epoch汇总信息
        epoch_summary = {
            'epoch': epoch,
            'num_batches': num_batches,
            'total_samples': total_samples,
            'timing': {
                'total_batch_time_seconds': total_batch_time,
                'total_data_loading_time_seconds': total_data_time,
                'total_training_time_seconds': total_training_time,
                'total_forward_time_seconds': total_forward_time,
                'total_backward_time_seconds': total_backward_time,
                'total_optimizer_time_seconds': total_optimizer_time
            },
            'averages': {
                'avg_batch_time_ms': avg_batch_time * 1000,
                'avg_data_time_ms': avg_data_time * 1000,
                'avg_training_time_ms': avg_training_time * 1000
            },
            'ratios': {
                'data_loading_ratio': data_ratio,
                'training_ratio': training_ratio,
                'forward_ratio': forward_ratio,
                'backward_ratio': backward_ratio,
                'optimizer_ratio': optimizer_ratio
            },
            'throughput_samples_per_sec': total_samples / total_batch_time if total_batch_time > 0 else 0,
            'timestamp': datetime.now().isoformat()
        }
        
        # 添加CPU和GPU利用率信息
        if len(self.current_epoch_cpu_samples) > 0:
            epoch_summary['cpu_utilization'] = {
                'mean': float(np.mean(self.current_epoch_cpu_samples)),
                'max': float(np.max(self.current_epoch_cpu_samples)),
                'min': float(np.min(self.current_epoch_cpu_samples))
            }
        
        if len(self.current_epoch_gpu_samples) > 0:
            epoch_summary['gpu_utilization'] = {
                'mean': float(np.mean(self.current_epoch_gpu_samples)),
                'max': float(np.max(self.current_epoch_gpu_samples)),
                'min': float(np.min(self.current_epoch_gpu_samples))
            }
        
        # 添加到epoch_summaries
        self.performance_data['epoch_summaries'].append(epoch_summary)
        
        # 输出epoch统计
        total_epochs = self.performance_data['metadata'].get('total_epochs', 140)
        print(f"\n性能监控Hook [Epoch {epoch}/{total_epochs} 完成]:")
        print(f"  总Batch数: {num_batches}, 总样本数: {total_samples}")
        print(f"  总Batch时间: {total_batch_time:.2f}秒 ({total_batch_time/60:.2f}分钟)")
        print(f"  平均Batch时间: {avg_batch_time*1000:.2f}ms")
        print(f"  数据加载: {total_data_time:.2f}秒 ({data_ratio:.1f}%)")
        print(f"  训练: {total_training_time:.2f}秒 ({training_ratio:.1f}%)")
        if total_forward_time > 0:
            print(f"    前向: {total_forward_time:.2f}秒 ({forward_ratio:.1f}%)")
        if total_backward_time > 0:
            print(f"    反向: {total_backward_time:.2f}秒 ({backward_ratio:.1f}%)")
        if total_optimizer_time > 0:
            print(f"    优化器: {total_optimizer_time:.2f}秒 ({optimizer_ratio:.1f}%)")
        if total_batch_time > 0:
            print(f"  吞吐量: {total_samples / total_batch_time:.2f} samples/sec")
        
        # 输出资源利用率
        if len(self.current_epoch_cpu_samples) > 0:
            avg_cpu = np.mean(self.current_epoch_cpu_samples)
            print(f"  CPU利用率: {avg_cpu:.2f}%")
        if len(self.current_epoch_gpu_samples) > 0:
            avg_gpu = np.mean(self.current_epoch_gpu_samples)
            print(f"  GPU利用率: {avg_gpu:.2f}%")
        
        # 保存epoch汇总到JSON
        try:
            self._save_incremental()
        except Exception as e:
            pass
    
    def hook_after_training(self):
        """训练完成后的hook - 输出总耗时和占比"""
        if self.training_start_time is None:
            return
        
        self.training_end_time = time.time()
        total_training_wall_time = self.training_end_time - self.training_start_time
        
        # 从所有epoch汇总中累加总时间
        total_data_time = 0
        total_training_time = 0
        total_forward_time = 0
        total_backward_time = 0
        total_optimizer_time = 0
        total_batch_time = 0
        total_samples = 0
        
        # 收集所有epoch的CPU和GPU利用率
        all_cpu_utilizations = []
        all_gpu_utilizations = []
        
        epoch_summaries = self.performance_data.get('epoch_summaries', [])
        for epoch_summary in epoch_summaries:
            timing = epoch_summary.get('timing', {})
            total_batch_time += timing.get('total_batch_time_seconds', 0)
            total_data_time += timing.get('total_data_loading_time_seconds', 0)
            total_training_time += timing.get('total_training_time_seconds', 0)
            total_forward_time += timing.get('total_forward_time_seconds', 0)
            total_backward_time += timing.get('total_backward_time_seconds', 0)
            total_optimizer_time += timing.get('total_optimizer_time_seconds', 0)
            total_samples += epoch_summary.get('total_samples', 0)
            
            # 收集CPU和GPU利用率
            if 'cpu_utilization' in epoch_summary:
                cpu_util = epoch_summary['cpu_utilization']
                all_cpu_utilizations.append(cpu_util.get('mean', 0))
            
            if 'gpu_utilization' in epoch_summary:
                gpu_util = epoch_summary['gpu_utilization']
                all_gpu_utilizations.append(gpu_util.get('mean', 0))
        
        # 计算占比（基于总batch时间）
        if total_batch_time > 0:
            data_ratio = (total_data_time / total_batch_time * 100)
            training_ratio = (total_training_time / total_batch_time * 100)
            forward_ratio = (total_forward_time / total_batch_time * 100) if total_forward_time > 0 else 0
            backward_ratio = (total_backward_time / total_batch_time * 100) if total_backward_time > 0 else 0
            optimizer_ratio = (total_optimizer_time / total_batch_time * 100) if total_optimizer_time > 0 else 0
        else:
            data_ratio = training_ratio = forward_ratio = backward_ratio = optimizer_ratio = 0
        
        # 计算CPU和GPU平均利用率
        avg_cpu_utilization = float(np.mean(all_cpu_utilizations)) if len(all_cpu_utilizations) > 0 else 0
        avg_gpu_utilization = float(np.mean(all_gpu_utilizations)) if len(all_gpu_utilizations) > 0 else 0
        
        # 保存到performance_data
        total_epochs = self.performance_data['metadata'].get('total_epochs', 140)
        completed_epochs = len(epoch_summaries)
        self.performance_data['training_summary'] = {
            'total_epochs': total_epochs,
            'completed_epochs': completed_epochs,
            'epoch_progress': f'{completed_epochs}/{total_epochs}',
            'total_wall_time_seconds': total_training_wall_time,
            'total_wall_time_hours': total_training_wall_time / 3600,
            'total_batch_time_seconds': total_batch_time,
            'total_data_loading_time_seconds': total_data_time,
            'total_training_time_seconds': total_training_time,
            'total_forward_time_seconds': total_forward_time,
            'total_backward_time_seconds': total_backward_time,
            'total_optimizer_time_seconds': total_optimizer_time,
            'total_samples_processed': total_samples,
            'time_ratios': {
                'data_loading_ratio': data_ratio,
                'training_ratio': training_ratio,
                'forward_ratio': forward_ratio,
                'backward_ratio': backward_ratio,
                'optimizer_ratio': optimizer_ratio
            },
            'resource_utilization': {
                'cpu_utilization_percent': {
                    'mean': avg_cpu_utilization,
                    'max': float(np.max(all_cpu_utilizations)) if len(all_cpu_utilizations) > 0 else 0,
                    'min': float(np.min(all_cpu_utilizations)) if len(all_cpu_utilizations) > 0 else 0
                },
                'gpu_utilization_percent': {
                    'mean': avg_gpu_utilization,
                    'max': float(np.max(all_gpu_utilizations)) if len(all_gpu_utilizations) > 0 else 0,
                    'min': float(np.min(all_gpu_utilizations)) if len(all_gpu_utilizations) > 0 else 0
                }
            }
        }
        
        # 更新训练日志的元数据
        self.training_log_data['metadata']['end_time'] = datetime.now().isoformat()
        self.training_log_data['metadata']['total_epochs'] = total_epochs
        self.training_log_data['metadata']['completed_epochs'] = completed_epochs
        self.training_log_data['metadata']['total_steps'] = len(self.training_log_data['steps'])
        self.training_log_data['metadata']['total_wall_time_seconds'] = total_training_wall_time
        self._save_training_log()
        print(f"\n训练日志已保存到: {self.training_log_path}")
        
        # 输出总统计信息
        total_epochs = self.performance_data['metadata'].get('total_epochs', 140)
        completed_epochs = len(epoch_summaries)
        print("\n" + "="*60)
        print(f"性能监控Hook: 训练完成 - 总统计信息 ({completed_epochs}/{total_epochs} epochs)")
        print("="*60)
        print(f"总耗时（墙钟时间）: {total_training_wall_time/3600:.2f} 小时 ({total_training_wall_time:.2f} 秒)")
        print(f"\n总Batch时间: {total_batch_time:.2f} 秒 ({total_batch_time/3600:.2f} 小时)")
        print(f"  数据加载总时间: {total_data_time:.2f} 秒 ({data_ratio:.2f}%)")
        print(f"  训练总时间: {total_training_time:.2f} 秒 ({training_ratio:.2f}%)")
        if total_forward_time > 0:
            print(f"    前向传播: {total_forward_time:.2f} 秒 ({forward_ratio:.2f}%)")
        if total_backward_time > 0:
            print(f"    反向传播: {total_backward_time:.2f} 秒 ({backward_ratio:.2f}%)")
        if total_optimizer_time > 0:
            print(f"    优化器更新: {total_optimizer_time:.2f} 秒 ({optimizer_ratio:.2f}%)")
        print(f"\n总处理样本数: {total_samples}")
        if total_batch_time > 0:
            print(f"平均吞吐量: {total_samples / total_batch_time:.2f} samples/sec")
        
        # 输出资源利用率
        print(f"\n资源利用率:")
        if len(all_cpu_utilizations) > 0:
            print(f"  CPU平均利用率: {avg_cpu_utilization:.2f}% (最大: {np.max(all_cpu_utilizations):.2f}%, 最小: {np.min(all_cpu_utilizations):.2f}%)")
        if len(all_gpu_utilizations) > 0:
            print(f"  GPU平均利用率: {avg_gpu_utilization:.2f}% (最大: {np.max(all_gpu_utilizations):.2f}%, 最小: {np.min(all_gpu_utilizations):.2f}%)")
        
        # 输出epoch汇总表格
        print("\n" + "="*60)
        print("Epoch汇总表格:")
        print("="*60)
        print(f"{'Epoch':<8} {'Batches':<10} {'Samples':<12} {'Batch时间(s)':<15} {'数据加载(%)':<15} {'训练(%)':<12} {'吞吐量':<12}")
        print("-"*60)
        
        # 显示每个epoch的信息
        epoch_summaries = self.performance_data.get('epoch_summaries', [])
        for epoch_summary in epoch_summaries:
            epoch_num = epoch_summary['epoch']
            num_batches = epoch_summary['num_batches']
            epoch_samples = epoch_summary['total_samples']
            epoch_batch_time = epoch_summary['timing']['total_batch_time_seconds']
            data_ratio = epoch_summary['ratios']['data_loading_ratio']
            training_ratio = epoch_summary['ratios']['training_ratio']
            throughput = epoch_summary['throughput_samples_per_sec']
            
            print(f"{epoch_num:<8} {num_batches:<10} {epoch_samples:<12} {epoch_batch_time:<15.2f} "
                  f"{data_ratio:<15.2f} {training_ratio:<12.2f} {throughput:<12.2f}")
        
        # 显示总计
        print("-"*60)
        total_batches = sum(es['num_batches'] for es in epoch_summaries)
        print(f"{'TOTAL':<8} {total_batches:<10} {total_samples:<12} {total_batch_time:<15.2f} "
              f"{data_ratio:<15.2f} {training_ratio:<12.2f} {total_samples / total_batch_time if total_batch_time > 0 else 0:<12.2f}")
        print("="*60)
    
    def _get_gpu_stats(self):
        """获取GPU统计信息"""
        stats = {}
        
        if not torch.cuda.is_available():
            return stats
        
        try:
            # 使用nvidia-smi获取详细信息
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', 
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                if lines:
                    # 取第一个GPU的数据（或所有GPU的平均值）
                    values = []
                    for line in lines:
                        parts = [p.strip() for p in line.split(',')]
                        if len(parts) >= 5:
                            try:
                                values.append({
                                    'utilization': float(parts[0]),
                                    'memory_used_mb': float(parts[1]),
                                    'memory_total_mb': float(parts[2]),
                                    'temperature': float(parts[3]),
                                    'power_watts': float(parts[4])
                                })
                            except ValueError:
                                continue
                    
                    if values:
                        # 如果是多GPU，取平均值
                        if len(values) == 1:
                            stats = values[0]
                        else:
                            stats = {
                                'utilization': np.mean([v['utilization'] for v in values]),
                                'memory_used_mb': np.mean([v['memory_used_mb'] for v in values]),
                                'memory_total_mb': np.mean([v['memory_total_mb'] for v in values]),
                                'temperature': np.mean([v['temperature'] for v in values]),
                                'power_watts': np.mean([v['power_watts'] for v in values])
                            }
        except Exception as e:
            # 如果nvidia-smi不可用，使用PyTorch API
            try:
                device = torch.cuda.current_device()
                stats['memory_used_mb'] = torch.cuda.memory_allocated(device) / (1024 ** 2)
                stats['memory_total_mb'] = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
            except:
                pass
        
        return stats
    
    def compute_stability_metrics(self):
        """计算稳定性指标（基于所有epoch汇总数据）"""
        stability = self.performance_data['stability_metrics']
        
        # 从epoch汇总中收集所有batch时间
        epoch_summaries = self.performance_data.get('epoch_summaries', [])
        if len(epoch_summaries) > 0:
            # 收集所有epoch的平均batch时间
            batch_times_list = []
            data_times_list = []
            training_times_list = []
            throughput_list = []
            
            for epoch_summary in epoch_summaries:
                avg_batch_time = epoch_summary['averages']['avg_batch_time_ms'] / 1000
                avg_data_time = epoch_summary['averages']['avg_data_time_ms'] / 1000
                avg_training_time = epoch_summary['averages']['avg_training_time_ms'] / 1000
                throughput = epoch_summary['throughput_samples_per_sec']
                
                batch_times_list.append(avg_batch_time)
                data_times_list.append(avg_data_time)
                training_times_list.append(avg_training_time)
                throughput_list.append(throughput)
            
            stability['batch_time_stats'] = {
                'mean': float(np.mean(batch_times_list)),
                'std': float(np.std(batch_times_list)),
                'min': float(np.min(batch_times_list)),
                'max': float(np.max(batch_times_list)),
                'cv': float(np.std(batch_times_list) / np.mean(batch_times_list)) if np.mean(batch_times_list) > 0 else 0,
                'count': len(batch_times_list)
            }
            
            # 数据加载时间统计
            stability['data_loading_stats'] = {
                'mean': float(np.mean(data_times_list)),
                'std': float(np.std(data_times_list)),
                'min': float(np.min(data_times_list)),
                'max': float(np.max(data_times_list)),
                'mean_ratio': float(np.mean(data_times_list) / np.mean(batch_times_list) * 100) if np.mean(batch_times_list) > 0 else 0
            }
            
            # 训练时间统计
            stability['training_time_stats'] = {
                'mean': float(np.mean(training_times_list)),
                'std': float(np.std(training_times_list)),
                'min': float(np.min(training_times_list)),
                'max': float(np.max(training_times_list)),
                'mean_ratio': float(np.mean(training_times_list) / np.mean(batch_times_list) * 100) if np.mean(batch_times_list) > 0 else 0
            }
            
            # 百分位数
            sorted_times = sorted(batch_times_list)
            stability['latency_percentiles'] = {
                'p50': float(np.percentile(sorted_times, 50)),
                'p90': float(np.percentile(sorted_times, 90)),
                'p95': float(np.percentile(sorted_times, 95)),
                'p99': float(np.percentile(sorted_times, 99))
            }
        
            # 吞吐量统计
            if len(throughput_list) > 0:
                stability['throughput_stats'] = {
                    'mean': float(np.mean(throughput_list)),
                    'std': float(np.std(throughput_list)),
                    'min': float(np.min(throughput_list)),
                    'max': float(np.max(throughput_list)),
                    'cv': float(np.std(throughput_list) / np.mean(throughput_list)) if np.mean(throughput_list) > 0 else 0,
                    'count': len(throughput_list)
                }
            
            # 计算step级别的详细统计（从epoch汇总中提取平均值）
            forward_times = []
            backward_times = []
            optimizer_times = []
            
            for epoch_summary in epoch_summaries:
                timing = epoch_summary.get('timing', {})
                num_batches = epoch_summary.get('num_batches', 1)
                if timing.get('total_forward_time_seconds', 0) > 0:
                    forward_times.append(timing['total_forward_time_seconds'] / num_batches)
                if timing.get('total_backward_time_seconds', 0) > 0:
                    backward_times.append(timing['total_backward_time_seconds'] / num_batches)
                if timing.get('total_optimizer_time_seconds', 0) > 0:
                    optimizer_times.append(timing['total_optimizer_time_seconds'] / num_batches)
            
            if forward_times:
                stability['forward_time_stats'] = {
                    'mean': float(np.mean(forward_times)),
                    'std': float(np.std(forward_times)),
                    'min': float(np.min(forward_times)),
                    'max': float(np.max(forward_times))
                }
            
            if backward_times:
                stability['backward_time_stats'] = {
                    'mean': float(np.mean(backward_times)),
                    'std': float(np.std(backward_times)),
                    'min': float(np.min(backward_times)),
                    'max': float(np.max(backward_times))
                }
            
            if optimizer_times:
                stability['optimizer_time_stats'] = {
                    'mean': float(np.mean(optimizer_times)),
                    'std': float(np.std(optimizer_times)),
                    'min': float(np.min(optimizer_times)),
                    'max': float(np.max(optimizer_times))
                }
        
        # GPU资源统计（从最后一个epoch的数据中获取）
        if len(self.current_epoch_gpu_samples) > 0:
            self.performance_data['resource_metrics']['gpu_utilization'] = {
                'mean': float(np.mean(self.current_epoch_gpu_samples)),
                'max': float(np.max(self.current_epoch_gpu_samples)),
                'min': float(np.min(self.current_epoch_gpu_samples))
            }
        
        if len(self.current_epoch_memory_samples) > 0:
            self.performance_data['resource_metrics']['memory_usage'] = {
                'mean_mb': float(np.mean(self.current_epoch_memory_samples)),
                'peak_mb': float(np.max(self.current_epoch_memory_samples)),
                'min_mb': float(np.min(self.current_epoch_memory_samples))
            }
        
        if len(self.current_epoch_temperature_samples) > 0:
            self.performance_data['resource_metrics']['temperature'] = {
                'mean': float(np.mean(self.current_epoch_temperature_samples)),
                'max': float(np.max(self.current_epoch_temperature_samples)),
                'min': float(np.min(self.current_epoch_temperature_samples))
            }
        
        if len(self.current_epoch_power_samples) > 0:
            self.performance_data['resource_metrics']['power'] = {
                'mean_watts': float(np.mean(self.current_epoch_power_samples)),
                'max_watts': float(np.max(self.current_epoch_power_samples)),
                'min_watts': float(np.min(self.current_epoch_power_samples))
            }
    
    def _save_incremental(self):
        """增量保存（不计算稳定性指标，快速保存）"""
        self.performance_data['metadata']['last_update'] = datetime.now().isoformat()
        
        output_dir = os.path.dirname(self.output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        try:
            with open(self.output_path, 'w', encoding='utf-8') as f:
                json.dump(self.performance_data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass  # 静默失败
    
    def _save_training_log(self):
        """保存训练日志到单独的JSON文件"""
        self.training_log_data['metadata']['last_update'] = datetime.now().isoformat()
        
        output_dir = os.path.dirname(self.training_log_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        try:
            with open(self.training_log_path, 'w', encoding='utf-8') as f:
                json.dump(self.training_log_data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass  # 静默失败
    
    def save(self, force=False):
        """保存性能数据到JSON文件
        
        Args:
            force: 如果为True，强制保存（即使没有epoch数据）；否则只在有数据时保存
        """
        # 更新元数据
        self.performance_data['metadata']['last_update'] = datetime.now().isoformat()
        
        # 检查是否有epoch汇总数据
        has_epoch_data = len(self.performance_data.get('epoch_summaries', [])) > 0
        
        if force or has_epoch_data:
            self.performance_data['metadata']['end_time'] = datetime.now().isoformat()
        
        # 如果训练已完成，调用hook_after_training计算总统计
        if self.training_start_time is not None and self.training_end_time is None:
            self.hook_after_training()
        
        # 计算稳定性指标（只在有数据时）
        if has_epoch_data:
            self.compute_stability_metrics()
        
        # 确保输出目录存在
        output_dir = os.path.dirname(self.output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        # 保存到JSON文件
        try:
            with open(self.output_path, 'w', encoding='utf-8') as f:
                json.dump(self.performance_data, f, indent=2, ensure_ascii=False)
            if force:
                print(f"性能数据已保存到: {self.output_path}")
        except Exception as e:
            print(f"保存性能数据时出错: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def get_summary(self):
        """获取性能摘要"""
        summary = {
            '环境': {
                'GPU型号': self.performance_data['environment'].get('gpu_info', 'N/A'),
                'CUDA版本': self.performance_data['environment'].get('cuda_version', 'N/A'),
                'PyTorch版本': self.performance_data['environment'].get('pytorch_version', 'N/A')
            },
            '模型配置': {
                '架构': self.performance_data['model_config'].get('architecture', 'N/A'),
                'Batch Size': self.performance_data['model_config'].get('batch_size', 'N/A')
            }
        }
        
        epoch_summaries = self.performance_data.get('epoch_summaries', [])
        if len(epoch_summaries) > 0:
            # 从所有epoch汇总中计算平均值
            avg_batch_times = [es['averages']['avg_batch_time_ms'] / 1000 for es in epoch_summaries]
            avg_data_times = [es['averages']['avg_data_time_ms'] / 1000 for es in epoch_summaries]
            avg_training_times = [es['averages']['avg_training_time_ms'] / 1000 for es in epoch_summaries]
            throughputs = [es['throughput_samples_per_sec'] for es in epoch_summaries]
            
            avg_batch_time = np.mean(avg_batch_times) if avg_batch_times else 0
            avg_data_time = np.mean(avg_data_times) if avg_data_times else 0
            avg_training_time = np.mean(avg_training_times) if avg_training_times else 0
            
            summary['性能指标'] = {
                '平均Batch时间(ms)': avg_batch_time * 1000,
                '平均数据加载时间(ms)': avg_data_time * 1000,
                '平均训练时间(ms)': avg_training_time * 1000,
                '数据加载占比(%)': (avg_data_time / avg_batch_time * 100) if avg_batch_time > 0 else 0,
                '训练占比(%)': (avg_training_time / avg_batch_time * 100) if avg_batch_time > 0 else 0,
                '平均吞吐量(samples/sec)': np.mean(throughputs) if throughputs else 0
            }
            
            # 添加step级别的详细统计
            stability = self.performance_data.get('stability_metrics', {})
            if 'forward_time_stats' in stability:
                summary['Step级别耗时'] = {
                    '前向传播(ms)': stability['forward_time_stats']['mean'] * 1000,
                    '反向传播(ms)': stability['backward_time_stats']['mean'] * 1000 if 'backward_time_stats' in stability else 'N/A',
                    '优化器更新(ms)': stability['optimizer_time_stats']['mean'] * 1000 if 'optimizer_time_stats' in stability else 'N/A'
                }
        
        return summary

