from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import time
import torch
from progress.bar import Bar
from models.data_parallel import DataParallel
from utils.utils import AverageMeter
from utils.performance_monitor import PerformanceMonitor
from utils.multi_gpu_debug import MultiGPUDebugger


class ModelWithLoss(torch.nn.Module):
  def __init__(self, model, loss):
    super(ModelWithLoss, self).__init__()
    self.model = model
    self.loss = loss
  
  def forward(self, batch):
    outputs = self.model(batch['input'])
    loss, loss_stats = self.loss(outputs, batch)
    return outputs[-1], loss, loss_stats

class BaseTrainer(object):
  def __init__(
    self, opt, model, optimizer=None, performance_monitor=None):
    self.opt = opt
    self.optimizer = optimizer
    self.loss_stats, self.loss = self._get_losses(opt)
    self.model_with_loss = ModelWithLoss(model, self.loss)
    self.performance_monitor = performance_monitor
    
    # 初始化多GPU调试器（仅在多GPU时启用）
    self.multi_gpu_debugger = None
    if len(opt.gpus) > 1:
      self.multi_gpu_debugger = MultiGPUDebugger(
        num_gpus=len(opt.gpus),
        enable_detailed_timing=True
      )
      self.multi_gpu_debugger.print_nccl_info()

  def set_device(self, gpus, chunk_sizes, device):
    # 确保模型在CPU上（如果还没有移动）
    if next(self.model_with_loss.parameters()).is_cuda:
      print('警告: 模型已在GPU上，先移动到CPU')
      self.model_with_loss = self.model_with_loss.cpu()
    
    if len(gpus) > 1:
      print(f'使用DataParallel，设备ID: {gpus}, chunk_sizes: {chunk_sizes}')
      # 确保device_ids正确（应该是[0, 1, ..., n-1]）
      assert gpus == list(range(len(gpus))), f'设备ID必须从0开始连续: {gpus}'
      self.model_with_loss = DataParallel(
        self.model_with_loss, device_ids=gpus, 
        chunk_sizes=chunk_sizes, debugger=self.multi_gpu_debugger).to(device)
    else:
      self.model_with_loss = self.model_with_loss.to(device)
    
    for state in self.optimizer.state.values():
      for k, v in state.items():
        if isinstance(v, torch.Tensor):
          state[k] = v.to(device=device, non_blocking=True)

  def run_epoch(self, phase, epoch, data_loader):
    model_with_loss = self.model_with_loss
    if phase == 'train':
      model_with_loss.train()
      # 训练开始前的hook
      if self.performance_monitor is not None and epoch == 1:
        self.performance_monitor.hook_before_training()
    else:
      if len(self.opt.gpus) > 1:
        model_with_loss = self.model_with_loss.module
      model_with_loss.eval()
      torch.cuda.empty_cache()

    opt = self.opt
    results = {}
    data_time, batch_time = AverageMeter(), AverageMeter()
    avg_loss_stats = {l: AverageMeter() for l in self.loss_stats}
    num_iters = len(data_loader) if opt.num_iters < 0 else opt.num_iters
    bar = Bar('{}/{}'.format(opt.task, opt.exp_id), max=num_iters)
    end = time.time()
    for iter_id, batch in enumerate(data_loader):
      if iter_id >= num_iters:
        break
      data_time.update(time.time() - end)
      
      # 记录数据加载时间
      if self.multi_gpu_debugger:
        self.multi_gpu_debugger.record_data_load_time(data_time.val)

      for k in batch:
        if k != 'meta':
          batch[k] = batch[k].to(device=opt.device, non_blocking=True)    
      
      # 前向传播计时（注意：DataParallel内部已经记录了详细时间）
      forward_start = time.time()
      output, loss, loss_stats = model_with_loss(batch)
      loss = loss.mean()
      torch.cuda.synchronize()  # 确保所有GPU操作完成
      forward_time = time.time() - forward_start
      
      # 记录前向传播时间（如果debugger存在，它已经记录了更详细的时间）
      if self.multi_gpu_debugger:
        self.multi_gpu_debugger.record_forward_time(forward_time)
      
      backward_time = 0
      optimizer_time = 0
      if phase == 'train':
        # 反向传播计时
        backward_start = time.time()
        self.optimizer.zero_grad()
        loss.backward()
        torch.cuda.synchronize()  # 确保反向传播完成
        backward_time = time.time() - backward_start
        
        if self.multi_gpu_debugger:
          self.multi_gpu_debugger.record_backward_time(backward_time)
        
        # 优化器更新计时
        optimizer_start = time.time()
        self.optimizer.step()
        torch.cuda.synchronize()  # 确保优化器更新完成
        optimizer_time = time.time() - optimizer_start
      
      batch_time.update(time.time() - end)
      end = time.time()
      
      # 采样GPU利用率（每10个iteration采样一次）
      if self.multi_gpu_debugger and iter_id % 10 == 0:
        self.multi_gpu_debugger.sample_gpu_utilization()
      
      # 打印性能统计（每50个iteration打印一次）
      if self.multi_gpu_debugger and iter_id > 0 and iter_id % 50 == 0:
        self.multi_gpu_debugger.print_timing_summary(iter_id, print_every=50)

      Bar.suffix = '{phase}: [{0}][{1}/{2}]|Tot: {total:} |ETA: {eta:} '.format(
        epoch, iter_id, num_iters, phase=phase,
        total=bar.elapsed_td, eta=bar.eta_td)
      for l in avg_loss_stats:
        avg_loss_stats[l].update(
          loss_stats[l].mean().item(), batch['input'].size(0))
        Bar.suffix = Bar.suffix + '|{} {:.4f} '.format(l, avg_loss_stats[l].avg)
      if not opt.hide_data_time:
        Bar.suffix = Bar.suffix + '|Data {dt.val:.3f}s({dt.avg:.3f}s) ' \
          '|Net {bt.avg:.3f}s'.format(dt=data_time, bt=batch_time)
      if opt.print_iter > 0:
        if iter_id % opt.print_iter == 0:
          print('{}/{}| {}'.format(opt.task, opt.exp_id, Bar.suffix)) 
      else:
        bar.next()
      
      if opt.debug > 0:
        self.debug(batch, output, iter_id)
      
      if opt.test:
        self.save_result(output, batch, results)
      
      # 记录性能指标（包含详细的step级别时间）
      if self.performance_monitor is not None:
        batch_size = batch['input'].size(0)
        # 提取loss统计信息（当前值和平均值）
        loss_dict = {}
        if phase == 'train':
          for l in avg_loss_stats:
            loss_dict[l] = {
              'current': avg_loss_stats[l].val,
              'average': avg_loss_stats[l].avg
            }
          # 同时保存原始loss_stats（当前batch的loss）
          for l in loss_stats:
            if l not in loss_dict:
              loss_dict[l] = {
                'current': loss_stats[l].mean().item() if isinstance(loss_stats[l], torch.Tensor) else loss_stats[l],
                'average': avg_loss_stats[l].avg if l in avg_loss_stats else loss_stats[l].mean().item() if isinstance(loss_stats[l], torch.Tensor) else loss_stats[l]
              }
        
        self.performance_monitor.record_batch(
            batch_time.val, data_time.val, batch_size, epoch, iter_id,
            forward_time=forward_time if phase == 'train' else None,
            backward_time=backward_time if phase == 'train' else None,
            optimizer_time=optimizer_time if phase == 'train' else None,
            loss_stats=loss_dict if phase == 'train' else None,
            num_iters=num_iters,
            data_time_avg=data_time.avg if phase == 'train' else None,
            batch_time_avg=batch_time.avg if phase == 'train' else None
        )
      
      # 训练结束时进行性能诊断
      if phase == 'train' and iter_id == num_iters - 1 and self.multi_gpu_debugger:
        print("\n" + "="*60)
        print("训练结束，进行性能诊断...")
        print("="*60)
        self.multi_gpu_debugger.diagnose_bottleneck()
        self.multi_gpu_debugger.print_timing_summary(iter_id)
      
      del output, loss, loss_stats
    
    bar.finish()
    
    # Epoch结束后的hook
    if self.performance_monitor is not None and phase == 'train':
      self.performance_monitor.hook_after_epoch(epoch)
    
    ret = {k: v.avg for k, v in avg_loss_stats.items()}
    ret['time'] = bar.elapsed_td.total_seconds() / 60.
    return ret, results
  
  def debug(self, batch, output, iter_id):
    raise NotImplementedError

  def save_result(self, output, batch, results):
    raise NotImplementedError

  def _get_losses(self, opt):
    raise NotImplementedError
  
  def val(self, epoch, data_loader):
    return self.run_epoch('val', epoch, data_loader)

  def train(self, epoch, data_loader):
    return self.run_epoch('train', epoch, data_loader)