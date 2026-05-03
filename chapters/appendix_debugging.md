# Appendix: 常见问题与调试指南

> **本章目标**：解决训练中的常见问题，提供调试技巧

---

## 常见错误

### 1. NaN Loss

**原因**：
- 学习率过高
- 梯度爆炸
- 数值不稳定

**解决方法**：
```python
# 1. 降低学习率
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

# 2. 添加 gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 3. 检查数据
assert not torch.isnan(x).any(), "Input contains NaN!"
assert not torch.isinf(x).any(), "Input contains Inf!"

# 4. 使用 AMP（混合精度）
from torch.cuda.amp import autocast
with autocast():
    logits = model(x)
```

### 2. CUDA Out of Memory

**原因**：
- Batch size 过大
- 序列长度过长
- 模型太大

**解决方法**：
```python
# 1. 减小 batch size
batch_size = 8  # 从 16 降到 8

# 2. 使用梯度检查点
model = create_model(use_checkpoint=True)

# 3. 使用 gradient accumulation
accumulation_steps = 4
effective_batch_size = batch_size * accumulation_steps

# 4. 清理 GPU 缓存
torch.cuda.empty_cache()

# 5. 使用混合精度
from torch.cuda.amp import autocast
```

### 3. 梯度消失

**原因**：
- 深网络
- 激活函数（ReLU）
- 学习率太低

**解决方法**：
```python
# 1. 使用 GELU 替代 ReLU
self.act = nn.GELU()  # 而非 nn.ReLU()

# 2. 添加 residual connections
x = x + sublayer(x)

# 3. 使用 Pre-LN
x = x + sublayer(layer_norm(x))
```

### 4. 生成重复内容

**原因**：
- Temperature 太低
- 采样策略过于确定
- 模型过拟合

**解决方法**：
```python
# 1. 增加 temperature
generated = model.generate(idx, temperature=1.2)

# 2. 使用 top-k 或 nucleus sampling
generated = model.generate(idx, top_k=50)

# 3. 打乱数据
dataloader = DataLoader(dataset, shuffle=True)
```

---

## 调试技巧

### 1. 打印调试

```python
def debug_forward(self, x):
    print(f"Input shape: {x.shape}")
    print(f"Input mean: {x.mean():.4f}, std: {x.std():.4f}")

    qkv = self.c_attn(x)
    print(f"After c_attn: {qkv.shape}")

    attn_weights = torch.softmax(scores, dim=-1)
    print(f"Attention weights: {attn_weights[0, 0, :5]}")

    return output
```

### 2. PyTorch Profiler

```python
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True
) as prof:
    for batch in dataloader:
        output = model(batch)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

### 3. TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment_1')

for step, batch in enumerate(dataloader):
    loss = train_step(batch)

    writer.add_scalar('Loss/train', loss, step)
    writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], step)

writer.close()
```

查看：
```bash
tensorboard --logdir runs/
```

---

## 性能优化

### 1. 数据加载优化

```python
from torch.utils.data import DataLoader

dataloader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,  # 多进程加载
    pin_memory=True,  # 固定内存
    prefetch_factor=2  # 预取
)
```

### 2. 模型优化

```python
# 编译模型（PyTorch 2.0+）
model = torch.compile(model)

# 使用 eval 模式时关闭 dropout
model.eval()

# 使用 @torch.no_grad() 装饰器
with torch.no_grad():
    output = model(x)
```

---

## 资源推荐

### 工具
- **PyTorch Profiler**：性能分析
- **TensorBoard**：可视化训练
- **Weights & Biases**：实验追踪
- **nvtop**：GPU 监控

### 文档
- PyTorch 官方文档
- Hugging Face Transformers 文档
- nanoGPT 代码

### 社区
- PyTorch 论坛
- Stack Overflow（标签：pytorch）
- Reddit：r/MachineLearning

---

## 检查清单

- [ ] 识别并修复 NaN loss
- [ ] 解决 CUDA OOM 问题
- [ ] 调试梯度消失
- [ ] 优化数据加载
- [ ] 使用性能分析工具
- [ ] 可视化训练曲线

---

## 思考题

1. **如何快速定位问题？**
   - 提示：二分法、模块测试

2. **为什么需要设置随机种子？**
   - 提示：可重复性、对比实验

3. **如何判断训练是否正常？**
   - 提示：loss 下降、梯度范数、生成质量
