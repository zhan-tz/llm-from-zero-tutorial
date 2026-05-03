# Chapter 5: 训练循环与优化策略

> **本章目标**：实现完整的训练循环，应用各种优化策略
>
> **预计时间**：4-6 小时

---

## 核心组件

### 1. Learning Rate Schedule

**Cosine Annealing**

```python
import math

def get_lr_schedule(optimizer, warmup_steps, total_steps, min_lr=0):
    """Cosine learning rate schedule with warmup."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress)) + min_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
```

### 2. Gradient Clipping

**防止梯度爆炸**

```python
max_norm = 1.0
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
```

### 3. Weight Decay

**正则化**

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.1  # L2 正则化
)
```

---

## 完整训练脚本

```python
"""
Complete Training Loop with Optimization
=================================

Comprehensive training script with all optimizations.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import time
from model import GPT, create_model
from dataset import TinyStoriesDataset
import math


def get_lr_schedule(optimizer, warmup_steps, total_steps, min_lr=0):
    """Cosine learning rate schedule."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress)) + min_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(config):
    """Complete training loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model()
    model = model.to(device)

    dataset = TinyStoriesDataset(config['data_path'], block_size=config['block_size'])

    train_loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scaler = GradScaler()

    total_steps = len(train_loader) * config['epochs']
    scheduler = get_lr_schedule(optimizer, config['warmup_steps'], total_steps)

    print(f"Training for {config['epochs']} epochs ({total_steps} steps)")
    print(f"Warmup: {config['warmup_steps']} steps")

    step = 0
    for epoch in range(config['epochs']):
        epoch_start = time.time()

        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            with autocast():
                logits = model(x)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1)
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            step += 1

            if step % 100 == 0:
                lr = optimizer.param_groups[0]['lr']
                print(f"Step {step}, Loss: {loss.item():.4f}, LR: {lr:.6f}")

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1} completed in {epoch_time:.1f}s")

    torch.save(model.state_dict(), "final_model.pt")
    print("\nTraining complete!")


if __name__ == "__main__":
    config = {
        'data_path': 'data/tinystories_processed.pt',
        'block_size': 1024,
        'batch_size': 16,
        'lr': 3e-4,
        'weight_decay': 0.1,
        'warmup_steps': 2000,
        'epochs': 10
    }

    train(config)
```

---

## 检查清单

- [ ] 实现 cosine learning rate schedule
- [ ] 应用 gradient clipping
- [ ] 使用 weight decay
- [ ] 监控学习率变化
- [ ] 记录训练曲线

---

## 思考题

1. **为什么需要 warmup？**
   - 提示：初始状态、梯度大小

2. **Cosine decay 的优势是什么？**
   - 提示：平滑、避免骤降

3. **如何选择 warmup 步数？**
   - 提示：总步数、稳定性
