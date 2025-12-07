# DualTalk 项目总结文档

## 📋 项目概述

**项目名称**: DualTalk - 双人对话面部表情生成模型

**任务目标**: 
- 训练一个能够根据两个说话者的音频和对方的面部表情，生成当前说话者面部表情的模型
- 使用 UniTalker 单说话者模型的输出作为输入特征之一
- 完成训练后评估模型性能指标

**项目状态**: ✅ 训练进行中（已完成 125+ epochs）

---

## 🎯 完成的主要工作

### 1. 数据加载器改造 (`dataset_train.py`)
- **核心改动**: 将数据加载从使用双说话者的 GT 数据改为使用 UniTalker 单说话者模型的输出
- **关键修改点**:
  - `BSDataset.__init__()`: 添加 `unitalker_single_dir` 参数
  - `BSDataset.__getitem__()`: 动态读取 UniTalker 生成的 `.pt` 文件
  - `get_metadata()`: 移除对对方 speaker 的 `.npz` 文件依赖，只加载音频
  - 数据切片逻辑：按 200 帧切片，确保音频和表情数据对齐

### 2. 训练脚本优化 (`main.py`)
- **修复的问题**:
  - ✅ 修复梯度清零逻辑（每个 epoch 开始时清零）
  - ✅ 修复验证循环中的变量作用域问题
  - ✅ 修复 TensorBoard 记录逻辑（保存所有损失值到列表）
  - ✅ 添加训练/验证损失的详细记录
- **改进**:
  - 每 2 个 epoch 保存一次模型（`model_{epoch}.pth`）
  - 完整的训练日志记录（`training_log.txt`）
  - TensorBoard 可视化支持

### 3. 测试脚本改进 (`test.py`)
- 添加 `--model_name` 参数，支持指定任意模型文件
- 避免每次测试都需要手动创建软链接

### 4. Debug 模式优化
- 修复 debug 模式下 val DataLoader 为空的问题
- 根据 `batch_size` 动态设置 val 数据量：`max(50, args.batch_size * 2)`
- 修复 PyTorch 1.12.1 兼容性问题（移除 `weights_only` 参数）

---

## 📊 当前训练进度

### 训练状态
- **当前 Epoch**: 126+ (训练进行中)
- **训练时长**: 约 10+ 小时（从 epoch 61 开始通宵训练）
- **最佳模型**: **Epoch 126** (`model_126.pth`) ⭐
  - **Val Loss**: 0.4339 (最低)
  - **Train Loss**: 0.1241
  - **次佳模型**: Epoch 125 (`model_124.pth`) - Val Loss: 0.4340

### Loss 趋势
- **初始状态** (Epoch 1): Train Loss: 0.8266, Val Loss: 0.7063
- **昨晚状态** (Epoch 59): Train Loss: 0.1995, Val Loss: 0.4567
- **当前最佳** (Epoch 125): Train Loss: 0.1247, Val Loss: 0.4340
- **改进幅度**: Val Loss 从 0.4567 → 0.4340 (下降约 5%)

### 训练配置
- **学习率**: 初始 0.0001，当前 0.0000410 (StepLR scheduler, step_size=50, gamma=0.8)
- **Batch Size**: 32
- **Gradient Accumulation**: 1
- **Max Seq Len**: 1800
- **Num Workers**: 8
- **设备**: 双 GPU (使用 accelerate 多卡训练)

---

## 📁 关键文件路径

### 代码文件
```
/home/gyf/test/DualTalk/
├── main.py                    # 主训练脚本
├── dataset_train.py           # 训练数据加载器（已改造）
├── dataset_test.py            # 测试数据加载器
├── test.py                    # 测试脚本
├── DualTalk.py                # 模型定义
├── wav2vec.py                 # Wav2Vec2 特征提取
└── metric/metric.py           # 评估指标计算
```

### 数据路径
```bash
# 训练数据
训练集: ./data/train/          # 包含 .npz 和 .wav 文件
验证集: ./data/test/            # 包含 .npz 和 .wav 文件

# UniTalker 单说话者输出（关键！）
UniTalker 训练数据: /nvme0/dualtalk/data/unitalker_single/train/
UniTalker 验证数据: /nvme0/dualtalk/data/unitalker_single/test/
# 格式: {speaker_name}.pt，每个文件包含 [total_frames, 53] 的 tensor
# 其中 53 维 = 50维(exp) + 3维(jaw)

# 数据缓存
缓存目录: /nvme0/dualtalk/data/cache/
├── train_unitalker.pt         # 训练集元数据缓存
└── val_unitalker.pt           # 验证集元数据缓存
```

### 模型和结果路径
```bash
# 模型保存路径
模型目录: /nvme0/dualtalk/save_DualTalk/
├── model_{epoch}.pth          # 每 2 个 epoch 保存一次
├── training_log.txt           # 训练日志
└── log/                       # TensorBoard 日志
    └── events.out.tfevents.*

# 测试结果路径
结果目录: ./result_DualTalk/
└── {file_name}.npy            # 预测结果（blendshape 参数）
```

### 软链接（如有需要）
```bash
# 如果需要创建软链接（通常不需要，使用 --model_name 参数即可）
ln -s /nvme0/dualtalk/save_DualTalk/model_124.pth ./model/DualTalk.pth
```

---

## 🚀 使用指南

### 1. 继续训练

```bash
cd /home/gyf/test/DualTalk

# 使用 accelerate 多卡训练
accelerate launch main.py \
    --train_data_path ./data/train/ \
    --val_data_path ./data/test/ \
    --save_path /nvme0/dualtalk/save_DualTalk \
    --unitalker_single_dir /nvme0/dualtalk/data/unitalker_single \
    --batch_size 32 \
    --max_epoch 200 \
    --lr 0.0001

# Debug 模式（快速测试）
accelerate launch main.py --debug
```

### 2. 查看训练进度

```bash
# 查看训练日志
tail -f /nvme0/dualtalk/save_DualTalk/training_log.txt

# 启动 TensorBoard
tensorboard --logdir=/nvme0/dualtalk/save_DualTalk/log --port=6006
# 然后在浏览器访问 http://localhost:6006
```

### 3. 测试模型

```bash
# 使用最佳模型测试
python test.py \
    --model_name model_124.pth \
    --save_path /nvme0/dualtalk/save_DualTalk \
    --result_path result_DualTalk \
    --test_data_path ./data/test/ \
    --batch_size 1
```

### 4. 评估指标

```bash
# 运行评估脚本（需要先完成测试生成结果）
python metric/metric.py \
    --pred_path result_DualTalk/ \
    --gt_path ./data/test/ \
    --output_path ./metric/results/
```

---

## 🔍 关键配置参数

### 训练参数 (`main.py`)
```python
--train_data_path: "./data/train/"              # 训练数据路径
--val_data_path: "./data/test/"               # 验证数据路径
--save_path: "/nvme0/dualtalk/save_DualTalk"   # 模型保存路径
--unitalker_single_dir: "/nvme0/dualtalk/data/unitalker_single"  # UniTalker 数据路径
--batch_size: 32                                # 批次大小
--max_epoch: 1000                               # 最大训练轮数
--lr: 0.0001                                    # 初始学习率
--max_seq_len: 1800                            # 最大序列长度
--num_workers: 8                                # 数据加载线程数
--gradient_accumulation_steps: 1                # 梯度累积步数
--debug: False                                  # Debug 模式
```

### 数据加载参数 (`dataset_train.py`)
```python
time_len: 200                                   # 数据切片长度（帧数）
process_dir: "/nvme0/dualtalk/data/cache"       # 数据缓存目录
```

---

## ⚠️ 重要注意事项

### 1. UniTalker 数据依赖
- **关键**: 训练数据加载器依赖 UniTalker 生成的单说话者输出
- 路径结构必须正确：
  ```
  /nvme0/dualtalk/data/unitalker_single/
  ├── train/
  │   ├── {speaker1_name}.pt
  │   ├── {speaker2_name}.pt
  │   └── ...
  └── test/
      ├── {speaker1_name}.pt
      └── ...
  ```
- 每个 `.pt` 文件格式：`torch.Tensor`，shape `[total_frames, 53]`
  - 前 50 维：expression (exp)
  - 后 3 维：jaw pose

### 2. 数据文件名格式
- 训练数据文件名格式：`{base_name}_speaker{1|2}.{npz|wav}`
- UniTalker 文件名格式：`{base_name}_speaker{1|2}.pt`
- 数据加载器会自动匹配对应的 UniTalker 文件

### 3. 模型保存策略
- 每 **2 个 epoch** 保存一次模型
- 模型文件名：`model_{epoch}.pth`
- 注意：`model_124.pth` 对应的是 **Epoch 125** 的结果（因为从 epoch 1 开始计数）

### 4. 训练停止条件
- 根据师兄要求：**loss 差不多平了就可以停**
- 当前观察：Val Loss 在 0.43-0.44 区间波动
- 建议：如果接下来 10-15 个 epoch val loss 无明显改善，可以停止训练

### 5. 磁盘空间
- 当前可用空间：289GB（充足）
- 每个模型文件约 200-500MB
- 预计 100 个 epoch 需要约 10-20GB

---

## 📈 训练监控

### 查看最佳模型
```bash
# 从训练日志中找到 val loss 最低的 epoch
grep "Val Loss" /nvme0/dualtalk/save_DualTalk/training_log.txt | sort -k4 -n | head -1

# 当前最佳（截至 Epoch 125）
# Epoch 125, Train Loss: 0.1246595, Val Loss: 0.4340402
```

### TensorBoard 可视化
```bash
# 启动 TensorBoard
tensorboard --logdir=/nvme0/dualtalk/save_DualTalk/log --port=6006

# 查看的指标
# - Train/epoch_loss: 训练损失
# - Val/loss: 验证损失
# - Train/epoch_exp_loss: 表情损失
# - Train/epoch_jaw_loss: 下巴损失
# - Train/epoch_neck_loss: 颈部损失
# - Train/epoch_vel_loss: 速度损失
# - LR: 学习率变化
```

---

## 🔧 故障排查

### 1. 训练中断
- 检查 tmux 会话是否还在运行：`tmux ls`
- 查看训练日志是否有错误：`tail -100 /nvme0/dualtalk/save_DualTalk/training_log.txt`
- 如果中断，可以从最近的 checkpoint 继续训练（需要修改 `--last_train` 参数）

### 2. UniTalker 文件缺失
- 错误信息：`FileNotFoundError: UniTalker file not found`
- 检查路径：`ls /nvme0/dualtalk/data/unitalker_single/train/ | head`
- 确保文件名格式正确

### 3. 内存不足
- 减少 `batch_size`
- 减少 `num_workers`
- 使用 `gradient_accumulation_steps` 来模拟更大的 batch size

### 4. 数据加载慢
- 检查数据缓存是否存在：`ls /nvme0/dualtalk/data/cache/`
- 如果缓存损坏，删除后重新生成

---

## 📝 下一步工作

### 1. 训练完成后的任务
- [ ] 从所有保存的模型中找出 val loss 最低的
- [ ] 使用最佳模型在测试集上生成预测结果
- [ ] 运行评估指标脚本计算性能指标
- [ ] 与师兄讨论结果，决定是否需要继续训练或调整

### 2. 可能的优化方向
- 如果 val loss 还在下降，可以继续训练
- 如果出现明显过拟合（train loss 继续降，val loss 不降），考虑：
  - 增加正则化
  - 调整学习率
  - 早停策略

---

## 👥 接手指南

### 快速上手步骤

1. **检查训练状态**
   ```bash
   cd /home/gyf/test/DualTalk
   tmux ls                    # 查看是否有训练会话
   tail -20 save_DualTalk/training_log.txt  # 查看最新进度
   ```

2. **查看当前最佳模型**
   ```bash
   grep "Val Loss" save_DualTalk/training_log.txt | tail -20
   # 找到 val loss 最低的 epoch
   ```

3. **继续训练（如需要）**
   ```bash
   # 进入 tmux 会话查看
   tmux attach -t 0
   
   # 或重新启动训练
   accelerate launch main.py --save_path /nvme0/dualtalk/save_DualTalk
   ```

4. **测试模型**
   ```bash
   # 使用最佳模型（例如 model_124.pth）
   python test.py --model_name model_124.pth \
       --save_path /nvme0/dualtalk/save_DualTalk \
       --result_path result_DualTalk
   ```

5. **评估指标**
   ```bash
   python metric/metric.py --pred_path result_DualTalk/ --gt_path ./data/test/
   ```

### 关键文件检查清单
- [ ] 训练数据路径存在：`./data/train/`, `./data/test/`
- [ ] UniTalker 数据路径存在：`/nvme0/dualtalk/data/unitalker_single/`
- [ ] 模型保存路径存在：`/nvme0/dualtalk/save_DualTalk/`
- [ ] 数据缓存路径存在：`/nvme0/dualtalk/data/cache/`
- [ ] 训练日志可读：`/nvme0/dualtalk/save_DualTalk/training_log.txt`

---

## 📞 联系信息

如有问题，请参考：
- 训练日志：`/nvme0/dualtalk/save_DualTalk/training_log.txt`
- TensorBoard：`tensorboard --logdir=/nvme0/dualtalk/save_DualTalk/log`
- 代码注释：各文件中有详细的中文注释说明关键逻辑

---

**文档更新时间**: 2025-12-07  
**训练状态**: 进行中 (Epoch 126+)  
**最佳模型**: Epoch 126 (model_126.pth, Val Loss: 0.4339) ⭐

### 最佳模型 Top 5
1. **Epoch 126** - Val Loss: **0.4339** (model_126.pth) ⭐
2. Epoch 125 - Val Loss: 0.4340 (model_124.pth)
3. Epoch 121 - Val Loss: 0.4347 (model_120.pth)
4. Epoch 124 - Val Loss: 0.4355 (model_122.pth)
5. Epoch 112 - Val Loss: 0.4358 (model_110.pth)

