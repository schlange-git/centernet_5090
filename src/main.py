from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import _init_paths

import os
import sys
import signal
import atexit
import time

import torch
import torch.utils.data
from opts import opts
from models.model import create_model, load_model, save_model
from models.data_parallel import DataParallel
from logger import Logger
from datasets.dataset_factory import get_dataset
from trains.train_factory import train_factory
from utils.performance_monitor import PerformanceMonitor


def main(opt):
  torch.manual_seed(opt.seed)
  
  # 必须在初始化CUDA之前设置CUDA_VISIBLE_DEVICES
  os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
  
  # 设置CUDA_VISIBLE_DEVICES后，设备ID会重新映射，需要更新opt.gpus
  # 设置后可见的设备总是从0开始编号
  original_gpus = opt.gpus.copy()
  if opt.gpus[0] >= 0:
    num_gpus = len(opt.gpus)
    opt.gpus = list(range(num_gpus))  # 重新映射为 [0, 1, ..., n-1]
    print(f'设备重新映射: 物理GPU {original_gpus} (CUDA_VISIBLE_DEVICES={opt.gpus_str}) -> 逻辑设备: {opt.gpus}')
  
  # 设置NCCL环境变量以解决多GPU通信问题
  if len(opt.gpus) > 1:
    # 启用NCCL调试（可选，需要时取消注释）
    # os.environ['NCCL_DEBUG'] = 'INFO'
    # 注意：P2P禁用可能导致性能下降，如果GPU支持P2P，建议启用
    # 先尝试不禁用P2P，如果出错再禁用
    if 'NCCL_P2P_DISABLE' not in os.environ:
      os.environ['NCCL_P2P_DISABLE'] = '0'  # 默认启用P2P以提高性能
      print('提示: 默认启用P2P以提高性能，如果遇到NCCL错误，可以设置 NCCL_P2P_DISABLE=1')
    # 禁用InfiniBand（如果不可用）
    if 'NCCL_IB_DISABLE' not in os.environ:
      os.environ['NCCL_IB_DISABLE'] = '1'
    # 使用TCP socket进行通信（如果设置了）
    if 'NCCL_SOCKET_IFNAME' not in os.environ:
      os.environ['NCCL_SOCKET_IFNAME'] = 'lo'  # 使用loopback接口
    # 设置超时时间
    if 'NCCL_TIMEOUT' not in os.environ:
      os.environ['NCCL_TIMEOUT'] = '1800'
    print('NCCL环境变量:')
    print(f'  NCCL_P2P_DISABLE={os.environ.get("NCCL_P2P_DISABLE")} (0=启用P2P, 1=禁用P2P)')
    print(f'  NCCL_IB_DISABLE={os.environ.get("NCCL_IB_DISABLE")}')
    print(f'  NCCL_SOCKET_IFNAME={os.environ.get("NCCL_SOCKET_IFNAME")}')
    print(f'  提示: 如果性能低，检查P2P是否启用')
  
  torch.backends.cudnn.benchmark = not opt.not_cuda_benchmark and not opt.test
  
  # 现在可以安全地打印CUDA信息（在设置CUDA_VISIBLE_DEVICES之后）
  try:
    print('cuDNN 状态: enabled={}, benchmark={}, deterministic={}, version={}'.format(
      torch.backends.cudnn.enabled,
      torch.backends.cudnn.benchmark,
      torch.backends.cudnn.deterministic,
      torch.backends.cudnn.version()
    ))
    print('CUDA 可用: {}, GPU 数量: {}'.format(
      torch.cuda.is_available(),
      torch.cuda.device_count() if torch.cuda.is_available() else 0
    ))
    # 打印GPU显存信息（现在显示的是重新映射后的设备）
    if torch.cuda.is_available():
      for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
        reserved = torch.cuda.memory_reserved(i) / (1024**3)  # GB
        total = props.total_memory / (1024**3)  # GB
        print('GPU {}: {} | 显存: {:.2f}GB / {:.2f}GB (已分配: {:.2f}GB)'.format(
          i, props.name, reserved, total, allocated))
  except Exception as _e:
    print('查询 cuDNN/CUDA 状态时出错: {}'.format(_e))
  
  Dataset = get_dataset(opt.dataset, opt.task)
  opt = opts().update_dataset_info_and_set_heads(opt, Dataset)
  print(opt)

  logger = Logger(opt)
  
  opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')
  
  print('Creating model...')
  # 模型在CPU上创建，稍后在set_device中移动到GPU
  model = create_model(opt.arch, opt.heads, opt.head_conv)
  optimizer = torch.optim.Adam(model.parameters(), opt.lr)
  start_epoch = 0
  if opt.load_model != '':
    model, optimizer, start_epoch = load_model(
      model, opt.load_model, optimizer, opt.resume, opt.lr, opt.lr_step)

  # 初始化性能监控器
  performance_monitor = PerformanceMonitor(opt, model, output_path='/data/CenterNet/performance.json')
  
  # 立即保存初始环境信息
  if not opt.test:
    try:
      performance_monitor.save(force=True)
      print("性能监控器已初始化，环境信息已保存")
    except Exception as e:
      print(f"初始化保存性能监控数据时出错: {e}")
  
  # 注册退出时保存性能数据的函数
  def save_performance_data():
    if not opt.test and performance_monitor is not None:
      try:
        performance_monitor.save(force=True)
        print("\n性能监控数据已保存")
      except Exception as e:
        print(f"\n保存性能监控数据时出错: {e}")
  
  # 注册信号处理和退出处理
  def signal_handler(signum, frame):
    print("\n收到中断信号，正在保存性能监控数据...")
    save_performance_data()
    sys.exit(0)
  
  signal.signal(signal.SIGINT, signal_handler)
  signal.signal(signal.SIGTERM, signal_handler)
  atexit.register(save_performance_data)
  
  Trainer = train_factory[opt.task]
  trainer = Trainer(opt, model, optimizer, performance_monitor=performance_monitor)
  trainer.set_device(opt.gpus, opt.chunk_sizes, opt.device)

  print('Setting up data...')
  val_loader = torch.utils.data.DataLoader(
      Dataset(opt, 'val'), 
      batch_size=1, 
      shuffle=False,
      num_workers=1,
      pin_memory=True
  )

  if opt.test:
    _, preds = trainer.val(0, val_loader)
    val_loader.dataset.run_eval(preds, opt.save_dir)
    return

  train_loader = torch.utils.data.DataLoader(
      Dataset(opt, 'train'), 
      batch_size=opt.batch_size, 
      shuffle=True,
      num_workers=opt.num_workers,
      pin_memory=True,
      drop_last=True
  )

  print('Starting training...')
  best = 1e10
  try:
    for epoch in range(start_epoch + 1, opt.num_epochs + 1):
      mark = epoch if opt.save_all else 'last'
      log_dict_train, _ = trainer.train(epoch, train_loader)
      logger.write('epoch: {} |'.format(epoch))
      for k, v in log_dict_train.items():
        logger.scalar_summary('train_{}'.format(k), v, epoch)
        logger.write('{} {:8f} | '.format(k, v))
      if opt.val_intervals > 0 and epoch % opt.val_intervals == 0:
        save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(mark)), 
                   epoch, model, optimizer)
        with torch.no_grad():
          log_dict_val, preds = trainer.val(epoch, val_loader)
        for k, v in log_dict_val.items():
          logger.scalar_summary('val_{}'.format(k), v, epoch)
          logger.write('{} {:8f} | '.format(k, v))
        if log_dict_val[opt.metric] < best:
          best = log_dict_val[opt.metric]
          save_model(os.path.join(opt.save_dir, 'model_best.pth'), 
                     epoch, model)
      else:
        save_model(os.path.join(opt.save_dir, 'model_last.pth'), 
                   epoch, model, optimizer)
      logger.write('\n')
      
      # 每个epoch结束时保存性能数据（增量保存）
      if not opt.test and performance_monitor is not None:
        try:
          performance_monitor.save(force=True)
        except Exception as e:
          print(f"保存性能监控数据时出错: {e}")
      
      if epoch in opt.lr_step:
        save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)), 
                   epoch, model, optimizer)
        lr = opt.lr * (0.1 ** (opt.lr_step.index(epoch) + 1))
        print('Drop LR to', lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
  except KeyboardInterrupt:
    print("\n训练被用户中断")
  except Exception as e:
    print(f"\n训练过程中出现错误: {e}")
    import traceback
    traceback.print_exc()
  finally:
    # 最终保存性能监控数据
    if not opt.test and performance_monitor is not None:
      try:
        # 标记训练结束时间
        if hasattr(performance_monitor, 'training_start_time') and performance_monitor.training_start_time is not None:
          performance_monitor.training_end_time = time.time()
          performance_monitor.hook_after_training()
        
        performance_monitor.save(force=True)
        print("\n性能监控摘要:")
        summary = performance_monitor.get_summary()
        for category, data in summary.items():
          print(f"\n{category}:")
          for key, value in data.items():
            print(f"  {key}: {value}")
      except Exception as e:
        print(f"\n最终保存性能监控数据时出错: {e}")
        import traceback
        traceback.print_exc()
    
    logger.close()

if __name__ == '__main__':
  opt = opts().parse()
  main(opt)