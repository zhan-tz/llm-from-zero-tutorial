# Chapter 8: 科研素养培养

> **本章目标**：学习实验设计、消融研究、结果分析
>
> **预计时间**：5-6 小时

---

## 实验设计

### 控制变量

**原则**：一次只改变一个变量

**示例**：

| 实验 | 学习率 | Batch Size | 其他 |
|------|---------|------------|------|
| Baseline | 3e-4 | 16 | 固定 |
| Exp 1 | 1e-3 | 16 | 固定 |
| Exp 2 | 3e-4 | 32 | 固定 |

### 随机种子

**为什么重要**：确保可重复性

```python
import random
import numpy as np
import torch

def set_seed(seed):
    """Set all random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
```

---

## 消融研究

### 定义

消融研究：逐步移除模型组件，观察影响

### 示例：Attention 的作用

**实验组**：
1. Baseline：完整模型
2. No Attention：移除 attention（随机初始化）
3. No MLP：移除 MLP
4. No Residual：移除残差连接

**方法**：
```python
def ablation_study(model_name, config):
    """Run ablation experiments."""
    results = {}

    for variant in ['baseline', 'no_attn', 'no_mlp', 'no_residual']:
        model = create_model(variant, config)
        val_loss = train_model(model, config)
        results[variant] = val_loss

    return results

results = ablation_study('gpt_small', config)

# 分析
print("Ablation Results:")
for variant, loss in results.items():
    print(f"  {variant}: {loss:.4f}")
```

---

## 结果分析与可视化

### Loss 曲线

```python
import matplotlib.pyplot as plt

def plot_loss_curve(losses, labels):
    """Plot training loss curves."""
    plt.figure(figsize=(10, 6))
    for loss, label in zip(losses, labels):
        plt.plot(loss, label=label)
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curves.png')
```

### 对比表格

| 方法 | Val Loss | Perplexity | 训练时间 |
|------|-----------|-------------|---------|
| Baseline | 2.34 | 10.38 | 8.5h |
| + Checkpoint | 2.35 | 10.49 | 9.2h |
| + AMP | 2.31 | 10.07 | 3.2h |

---

## 论文写作

### 方法部分

**包含内容**：
1. 模型架构
2. 训练设置
3. 超参数选择

**示例模板**：
```
We train a 124M parameter GPT model on the TinyStories dataset.
The model consists of 12 transformer layers with 12 attention heads and
an embedding dimension of 768. We use a cosine learning rate schedule
with 2000 warmup steps and train for 10 epochs.
```

### 结果部分

**包含内容**：
1. 主要指标（loss, perplexity）
2. 消融研究结果
3. 可视化图表
4. 定性结果（生成样本）

---

## 检查清单

- [ ] 设计控制变量实验
- [ ] 实现消融研究
- [ ] 分析实验结果
- [ ] 可视化数据
- [ ] 撰写实验报告

---

## 思考题

1. **消融研究的目标是什么？**
   - 提示：理解组件作用

2. **如何确保实验可重复？**
   - 提示：随机种子、环境固定

3. **什么构成好的实验报告？**
   - 提示：清晰、完整、可复现
