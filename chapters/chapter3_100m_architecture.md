# Chapter 3: 架构扩展到 0.1B（GPT-2 small 规模）

> **本章目标**：设计并实现 0.1B 参数的 GPT 模型，使用 TinyStories 数据集训练
>
> **预计时间**：8-10 小时
>
> **验证标准**：模型训练收敛，能生成连贯的短篇故事

---

## 📋 目录

1. [为什么是 0.1B？](#为什么是-01b)
2. [设计 0.1B 架构](#设计-01b-架构)
3. [内存与计算挑战](#内存与计算挑战)
4. [优化策略](#优化策略)
5. [实现](#实现)
6. [TinyStories 数据集](#tinystories-数据集)
7. [训练流程](#训练流程)
8. [性能分析](#性能分析)
9. [检查清单](#检查清单)

---

## 为什么是 0.1B？

### 参数量选择

**思考过程**：

**问题**：应该训练多大的模型？

**考虑因素**：
1. **可用资源**：单 GPU（如 RTX 3090: 24GB 显存）
2. **训练时间**：0.1B 模型需要数小时到数天
3. **实用价值**：0.1B 已经能执行许多下游任务
4. **教程友好**：可以快速迭代实验

**对比**：

| 模型 | 参数量 | 显存需求（训练） | 训练时间 | 能力 |
|--------|---------|------------------|---------|------|
| 12M | ~30M | ~2GB | ~1 小时 | 简单文本生成 |
| **0.1B** | ~100M | ~8-12GB | ~10-20 小时 | 短篇故事、QA |
| 1B | ~1B | ~80GB+ | 数天 | 复杂推理、多任务 |

**决策**：0.1B 是单 GPU 训练和教程展示的理想平衡点

---

## 设计 0.1B 架构

### 超参数选择

**GPT-2 small 参考架构**：

| 参数 | 值 | 说明 |
|--------|-----|------|
| `vocab_size` | 50304 | GPT-2 tokenizer |
| `block_size` | 1024 | 更长上下文 |
| `n_layer` | 12 | 标准深度 |
| `n_head` | 12 | 与层数匹配 |
| `n_embd` | 768 | 12 * 64 = 768 |
| `n_inner` | 3072 | 4 * 768 |

### 参数量估算

```python
vocab_size = 50304
n_embd = 768
n_layer = 12
n_head = 12
n_inner = 3072

# Embedding
embedding_params = vocab_size * n_embd  # 50304 * 768 = 38,633,472

# 每层
layer_params = 4 * n_embd * n_embd + 2 * n_embd * n_inner + n_inner
            = 4 * 768 * 768 + 2 * 768 * 3072 + 3072
            = 2,359,296 + 4,718,592 + 3,072
            = 7,080,960

# 12 层
total_layer_params = 12 * 7,080,960 = 84,971,520

# 总参数
total_params = embedding_params + total_layer_params
            = 38,633,472 + 84,971,520
            = 123,604,992

# 约为 124M (比 0.1B 略大，但可接受)
```

**调整**：如果严格需要 0.1B，可以：
- 减少层数到 10
- 或减小嵌入维度到 640

但 124M 仍然不算大，保持 GPT-2 small 的标准架构。

---

## 内存与计算挑战

### 显存需求分析

**训练时显存占用**：

```
1. 模型权重（FP32）：~494 MB
2. 梯度（FP32）：~494 MB
3. 优化器状态（AdamW）：~1.5 GB
   - 一阶矩（FP32）：~494 MB
   - 二阶矩（FP32）：~494 MB
   - 权重副本：~494 MB
4. 激活值（取决于 batch size 和序列长度）：
   - batch_size=16, seq_len=1024: ~2-3 GB
5. 总计：~2.5-3 GB (batch=16)

如果使用混合精度（FP16）：
- 模型权重：~247 MB
- 激活值：~1-1.5 GB
- 总计：~2 GB (batch=16)
```

### 计算量分析

**每个样本的 FLOPs**（浮点运算次数）：

```python
# 单个 Transformer Block
attention_flops = 2 * n_embd * n_embd * seq_len  # QKV 投影
mlp_flops = 2 * n_embd * n_inner + n_inner * n_embd  # MLP 投影
block_flops = attention_flops + mlp_flops

# 12 层
total_flops = 12 * block_flops

# 对于 batch_size=16, seq_len=1024:
total_flops ≈ 1000 G FLOPs/sample
```

**训练时间估算**：

```
GPU: RTX 3090 (35 TFLOPS)
FLOPs/sample: 1000 G
Throughput: 35 samples/sec
Time for 1M samples: ~8 小时
```

---

## 优化策略

### 1. 混合精度训练（Mixed Precision）

**原理**：使用 FP16 进行大部分计算，FP32 用于关键部分

**优势**：
- 显存减半
- 速度快 2-3x（Tensor Core 加速）

**实现**：PyTorch Automatic Mixed Precision (AMP)

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    logits = model(x)
    loss = criterion(logits, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 2. 梯度累积（Gradient Accumulation）

**原理**：模拟大 batch size，在多次 backward 后再更新参数

**为什么需要**：
- 小 GPU 显存限制 batch size
- 大 batch size 更稳定

**实现**：

```python
accumulation_steps = 4
effective_batch_size = batch_size * accumulation_steps

optimizer.zero_grad()

for i, (x, y) in enumerate(dataloader):
    with autocast():
        logits = model(x)
        loss = criterion(logits, y) / accumulation_steps

    scaler.scale(loss).backward()

    if (i + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

### 3. 梯度检查点（Gradient Checkpointing）

**原理**：不保存所有中间激活值，按需重新计算

**权衡**：
- 计算增加 30%（重新计算）
- 显存减少 50%（不保存激活值）

**实现**：

```python
from torch.utils.checkpoint import checkpoint

def forward(self, x):
    # 使用 checkpoint 替代直接调用
    x = x + checkpoint(self.attn, self.ln_1(x))
    x = x + checkpoint(self.mlp, self.ln_2(x))
    return x
```

---

## 实现

创建 `code/chapter3/model.py`：

```python
"""
0.1B Parameter GPT Model
========================

GPT-2 small architecture (124M parameters).
Optimized for memory efficiency with mixed precision support.
"""

import torch
import torch.nn as nn
from ..chapter1.attention import CausalSelfAttention
from ..chapter1.mlp import MLP


class Block(nn.Module):
    """
    Transformer block with gradient checkpointing support.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        n_inner: Hidden dimension for MLP (default: 4 * n_embd)
        dropout: Dropout probability
        use_checkpoint: Enable gradient checkpointing (reduces memory)
    """

    def __init__(self, n_embd, n_head, n_inner=None, dropout=0.0, use_checkpoint=False):
        super().__init__()

        self.n_embd = n_embd
        self.n_head = n_head
        self.use_checkpoint = use_checkpoint

        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, n_inner, dropout)

    def forward(self, x):
        """Forward pass with optional gradient checkpointing."""
        if self.use_checkpoint and self.training:
            x = x + torch.utils.checkpoint.checkpoint(
                self._forward_attn, self.ln_1(x)
            )
            x = x + torch.utils.checkpoint.checkpoint(
                self._forward_mlp, self.ln_2(x)
            )
        else:
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
        return x

    def _forward_attn(self, normed_x):
        """Helper for checkpointing."""
        return self.attn(normed_x)

    def _forward_mlp(self, normed_x):
        """Helper for checkpointing."""
        return self.mlp(normed_x)


class GPT(nn.Module):
    """
    GPT-2 small model (124M parameters).

    Args:
        vocab_size: Size of vocabulary
        block_size: Maximum sequence length
        n_layer: Number of transformer blocks
        n_head: Number of attention heads
        n_embd: Embedding dimension
        n_inner: Hidden dimension for MLP (default: 4 * n_embd)
        dropout: Dropout probability
        use_checkpoint: Enable gradient checkpointing
    """

    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, n_inner=None, dropout=0.0, use_checkpoint=False):
        super().__init__()

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.use_checkpoint = use_checkpoint

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, n_inner, dropout, use_checkpoint)
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using GPT-2 style."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx):
        """Forward pass."""
        batch, seq_len = idx.shape
        assert seq_len <= self.block_size

        tok_emb = self.wte(idx)
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)

        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Generate text autoregressively."""
        for _ in range(max_new_tokens):
            idx_crop = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]

            logits = self(idx_crop)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def create_model(use_checkpoint=False):
    """Create 0.1B parameter GPT model."""
    vocab_size = 50304
    block_size = 1024
    n_layer = 12
    n_head = 12
    n_embd = 768

    model = GPT(
        vocab_size, block_size, n_layer, n_head, n_embd,
        use_checkpoint=use_checkpoint
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created with {total_params:,} parameters")
    print(f"Gradient checkpointing: {use_checkpoint}")

    return model


if __name__ == "__main__":
    model = create_model(use_checkpoint=True)

    batch_size = 2
    seq_len = 256
    idx = torch.randint(0, 50304, (batch_size, seq_len))

    logits = model(idx)
    print(f"Output shape: {logits.shape}")

    model.eval()
    generated = model.generate(idx, max_new_tokens=10, temperature=1.0)
    print(f"Generated shape: {generated.shape}")
```

---

## TinyStories 数据集

### 为什么 TinyStories？

**设计目标**：
- 专为小模型（< 10M 参数）设计
- 高质量、语法正确的短篇故事
- 词汇简单，易于学习

**数据统计**：
- 训练样本：~2M 个故事
- 词汇量：~50,000 tokens
- 平均长度：~100 tokens/故事

### 数据准备

创建 `code/chapter3/data/download_tinystories.py`：

```python
"""
Download TinyStories Dataset
========================

Downloads and prepares TinyStories for training.
"""

import os
import requests


def download_tinystories():
    """Download TinyStories dataset."""
    url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz"
    save_path = "data/tinystories.tar.gz"

    print(f"Downloading from {url}...")
    print("Note: This is a large file (~1.5GB)")

    response = requests.get(url, stream=True)
    with open(save_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"Saved to {save_path}")
    print("\nExtracting...")
    os.system(f"tar -xzf {save_path} -C data/")
    print("Done!")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    download_tinystories()
```

### 数据加载

创建 `code/chapter3/data/dataset.py`：

```python
"""
Dataset Module for TinyStories
============================

Handles loading and batching TinyStories data.
"""

import torch
from torch.utils.data import Dataset
import json
from ..tokenizer import SimpleTokenizer


class TinyStoriesDataset(Dataset):
    """
    TinyStories dataset for training.

    Args:
        data_path: Path to TinyStories data file
        block_size: Maximum sequence length
    """

    def __init__(self, data_path, block_size=1024):
        self.block_size = block_size

        print(f"Loading data from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = [json.loads(line) for line in f]

        print(f"Loaded {len(self.data):,} stories")

        self.tokenizer = SimpleTokenizer('gpt2')

        print("Tokenizing stories...")
        self.tokens = []
        for story in self.data:
            text = story['text']
            tokens = self.tokenizer.encode(text)
            self.tokens.append(tokens)

        print(f"Tokenized all stories")

    def __len__(self):
        """Return number of stories."""
        return len(self.data)

    def __getitem__(self, idx):
        """
        Get a training sample.

        Returns:
            Tuple of (input_tokens, target_tokens)
        """
        story_tokens = self.tokens[idx]

        # Truncate or pad to block_size
        if len(story_tokens) > self.block_size:
            story_tokens = story_tokens[:self.block_size]
        elif len(story_tokens) < self.block_size:
            story_tokens = story_tokens + [0] * (self.block_size - len(story_tokens))

        # Create autoregressive targets
        input_tokens = torch.tensor(story_tokens[:-1], dtype=torch.long)
        target_tokens = torch.tensor(story_tokens[1:], dtype=torch.long)

        return input_tokens, target_tokens


def test_dataset():
    """Test dataset loading."""
    print("Testing TinyStories Dataset...")
    dataset = TinyStoriesDataset("data/TinyStories_all_data.txt", block_size=256)
    print(f"Dataset size: {len(dataset)}")

    x, y = dataset[0]
    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")


if __name__ == "__main__":
    test_dataset()
```

---

## 训练流程

### 训练脚本

创建 `code/chapter3/train.py`：

```python
"""
Training Script for 0.1B Model
=================================

Train GPT-2 small on TinyStories with mixed precision.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os
from torch.cuda.amp import autocast, GradScaler
from model import GPT, create_model
from data.dataset import TinyStoriesDataset


def train_model(config):
    """Train model with mixed precision and gradient accumulation."""
    print("=" * 60)
    print(f"Training {config['name']}")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print("\nCreating model...")
    model = create_model(use_checkpoint=config['use_checkpoint'])
    model = model.to(device)

    print("\nLoading data...")
    dataset = TinyStoriesDataset("data/TinyStories_all_data.txt", block_size=config['block_size'])

    train_size = int(0.95 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    print(f"Train samples: {train_size:,}")
    print(f"Val samples: {val_size:,}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    scaler = GradScaler()

    accumulation_steps = config.get('accumulation_steps', 4)
    print(f"Gradient accumulation: {accumulation_steps} steps")
    print(f"Effective batch size: {config['batch_size'] * accumulation_steps}")

    print("\nStarting training...")
    start_time = time.time()

    best_val_loss = float('inf')

    for epoch in range(config['num_epochs']):
        epoch_start = time.time()

        model.train()
        train_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with autocast():
                logits = model(x)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1)
                ) / accumulation_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += loss.item() * accumulation_steps

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item()*accumulation_steps:.4f}")

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)

                with autocast():
                    logits = model(x)
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        y.view(-1)
                    )

                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        epoch_time = time.time() - epoch_start

        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Time: {epoch_time:.2f}s")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = f"checkpoints/{config['name']}_best.pt"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  Saved best model (val_loss: {avg_val_loss:.4f})")

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Training completed in {total_time:.2f}s ({total_time/3600:.1f} hours)")
    print(f"Best val loss: {best_val_loss:.4f}")
    print("=" * 60)

    return model, best_val_loss


config = {
    'name': 'gpt_small',
    'block_size': 1024,
    'batch_size': 16,
    'learning_rate': 3e-4,
    'weight_decay': 0.1,
    'num_epochs': 10,
    'accumulation_steps': 4,
    'use_checkpoint': True
}


if __name__ == "__main__":
    train_model(config)
```

---

## 性能分析

### 预期性能

**硬件假设**：RTX 3090 (24GB VRAM)

| 配置 | Batch Size | 显存 | 吞吐量 | 10 小时训练样本数 |
|--------|------------|-------|---------|------------------|
| FP32 | 4 | ~18 GB | ~15 samples/s | ~540k |
| FP16 | 8 | ~10 GB | ~35 samples/s | ~1.26M |
| FP16 + Checkpoint | 16 | ~6 GB | ~25 samples/s | ~900k |

### 优化效果

**混合精度**：
- 显存减少 ~40%
- 速度提升 2-3x

**梯度检查点**：
- 显存减少 ~30%
- 速度降低 ~20%（重新计算）

**组合使用**：
- 显存减少 ~60%
- 速度提升 ~1.5-2x（净效果）

---

## 检查清单

完成本章后，你应该能够：

### 架构设计
- [ ] 理解 0.1B 模型的架构选择
- [ ] 计算模型的参数量和显存需求
- [ ] 分析训练的计算量

### 优化技术
- [ ] 实现混合精度训练
- [ ] 实现梯度累积
- [ ] 实现梯度检查点
- [ ] 理解每种技术的权衡

### 训练执行
- [ ] 在 TinyStories 数据集上训练 0.1B 模型
- [ ] 监控训练指标（loss、显存、吞吐量）
- [ ] 调试训练问题（NaN、OOM 等）

### 性能分析
- [ ] 对比不同优化策略的效果
- [ ] 评估训练效率（samples/s）
- [ ] 理解瓶颈所在（计算 vs 内存）

---

## 思考题

1. **为什么需要混合精度？**
   - 提示：显存限制、Tensor Core

2. **梯度检查点的权衡是什么？**
   - 提示：计算 vs 内存

3. **如何选择 batch size？**
   - 提示：显存、稳定性、训练时间

4. **0.1B 和 1B 模型的主要区别是什么？**
   - 提示：能力、资源需求、应用场景

---

## 下一步

**Chapter 4**: 数据处理与 TinyStories 数据集

我们将：
1. 深入理解 TinyStories 数据集
2. 分析数据分布和质量
3. 实现高级数据增强技术
4. 评估不同 tokenizer 的影响

---

**记住：0.1B 已经是大模型了！训练需要时间和资源，但收获是显著的。**
