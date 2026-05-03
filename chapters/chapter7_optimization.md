# Chapter 7: 进阶优化

> **本章目标**：掌握混合精度、梯度检查点等高级优化技术
>
> **预计时间**：4-5 小时

---

## 混合精度训练（AMP）

### 原理

**FP16 vs FP32**：
- FP16：半精度，显存减半，速度快（Tensor Core）
- FP32：单精度，精度高，显存大

**策略**：
- 前向传播：FP16
- Loss scaling：防止下溢
- 反向传播：FP32（梯度）
- 优化器：FP32

### 实现

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for x, y in dataloader:
    optimizer.zero_grad()

    with autocast():
        logits = model(x)
        loss = criterion(logits, y)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### 权衡

| 优势 | 劣势 |
|------|------|
| 显存减半 | 数值不稳定 |
| 速度快 2-3x | 需要调参 loss scale |
| 适合大模型 | 可能梯度消失 |

---

## 梯度检查点（Gradient Checkpointing）

### 原理

**问题**：
- 深网络需要保存所有中间激活值
- 显存占用大

**解决**：
- 不保存激活值，按需重新计算
- 权衡：显存减半，计算增加 30%

### 实现

```python
from torch.utils.checkpoint import checkpoint

class Block(nn.Module):
    def forward(self, x):
        if self.use_checkpoint:
            x = x + checkpoint(self.attn, self.ln_1(x))
            x = x + checkpoint(self.mlp, self.ln_2(x))
        else:
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
        return x
```

---

## 分布式训练（可选）

### Data Parallel

```python
model = nn.DataParallel(model)
```

### Distributed Data Parallel

```python
import torch.distributed as dist

dist.init_process_group(backend='nccl')
local_rank = dist.get_rank()
device = torch.device(f"cuda:{local_rank}")

model = model.to(device)
model = nn.parallel.DistributedDataParallel(
    model,
    device_ids=[local_rank]
)
```

---

## 检查清单

- [ ] 实现 AMP 训练
- [ ] 实现梯度检查点
- [ ] 理解每种技术的权衡
- [ ] 评估性能提升

---

## 思考题

1. **什么时候应该使用梯度检查点？**
   - 提示：显存限制 vs 计算时间

2. **AMP 的 loss scaling 如何工作？**
   - 提示：FP16 范围、防止下溢

3. **分布式训练的挑战是什么？**
   - 提示：通信开销、同步
