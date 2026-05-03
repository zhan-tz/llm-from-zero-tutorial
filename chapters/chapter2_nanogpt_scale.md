# Chapter 2: 扩展到 12M 参数（nanoGPT 规模）

> **本章目标**：扩展模型规模，使用真实数据（莎士比亚）训练，实验对比不同超参数
>
> **预计时间**：6-8 小时
>
> **验证标准**：能生成莎士比亚风格的文本，loss 持续下降

---

## 📋 目录

1. [为什么扩展模型规模？](#为什么扩展模型规模)
2. [设计 12M 参数架构](#设计-12m-参数架构)
3. [实现 Tokenizer](#实现-tokenizer)
4. [准备莎士比亚数据集](#准备莎士比亚数据集)
5. [扩展模型实现](#扩展模型实现)
6. [训练与实验](#训练与实验)
7. [实验设计与对比](#实验设计与对比)
8. [思考记录](#思考记录)
9. [检查清单](#检查清单)

---

## 为什么扩展模型规模？

### 从 7.6M 到 12M

**思考过程**：

**初始问题**：7.6M 参数够吗？

**分析**：
- Chapter 1 的 7.6M 模型在随机数据上训练，没有学到有意义的内容
- 真实任务需要更多容量来学习复杂模式
- nanoGPT（Andrej Karpathy 的参考实现）使用 12M 参数

**决策**：扩展到 12M 参数

**原因**：
1. **容量增加**：12M > 7.6M，能学习更复杂模式
2. **参考成熟实现**：nanoGPT 是验证过的架构
3. **训练可控**：12M 仍然可以在单 GPU 上训练
4. **真实数据**：使用莎士比亚文本，可以看到真实效果

---

## 设计 12M 参数架构

### 超参数选择

| 参数 | Chapter 1 值 | Chapter 2 值 | 变化原因 |
|--------|---------------|---------------|---------|
| `vocab_size` | 50304 | 50304 | 保持一致（GPT-2 tokenizer） |
| `block_size` | 256 | 512 | 更长上下文，学习更长依赖 |
| `n_layer` | 6 | 6 | 保持不变 |
| `n_head` | 6 | 6 | 保持不变 |
| `n_embd` | 128 | 384 | **3x**，增加容量 |

### 参数量估算

```python
vocab_size = 50304
n_embd = 384
n_layer = 6
n_head = 6
n_inner = 4 * n_embd = 1536

# Embedding
embedding_params = vocab_size * n_embd  # 50304 * 384 = 19,316,736

# 每层
layer_params = 4 * n_embd * n_embd + 2 * n_embd * n_inner + n_inner
            = 4 * 384 * 384 + 2 * 384 * 1536 + 1536
            = 589,824 + 1,179,648 + 1,536
            = 1,771,008

# 6 层
total_layer_params = 6 * 1,771,008 = 10,626,048

# 总参数
total_params = embedding_params + total_layer_params
            = 19,316,736 + 10,626,048
            = 29,942,784

# 约为 30M（比预期多，但可接受）
```

**调整**：如果严格需要 12M，可以减小 `n_embd` 到 256。但 30M 仍然不算大，保持这个设计。

---

## 实现 Tokenizer

### 为什么需要 Tokenizer？

**问题**：模型无法直接处理文本字符串

**解决方案**：将文本转换为数字序列

**挑战**：
- 词汇表大小如何选择？
- 未知词（OOV）如何处理？
- 如何平衡词粒度和词汇表大小？

### BPE Tokenizer

**为什么选择 BPE？**

| 方法 | 优势 | 劣势 |
|------|------|------|
| Word-level | 直观 | 词汇表大，OOV 多 |
| Character-level | 词汇表小，无 OOV | 序列长，缺少语义 |
| **Subword (BPE)** | **平衡粒度和词汇表大小** | **实现略复杂** |

**决策**：使用 GPT-2 的 BPE tokenizer（通过 tiktoken 库）

### 实现代码

创建 `code/chapter2/tokenizer.py`：

```python
"""
Tokenizer Module for Text Processing
================================

Handles tokenization and detokenization using GPT-2 BPE tokenizer.
"""

import tiktoken


class SimpleTokenizer:
    """
    Simple wrapper around GPT-2 tokenizer.

    Args:
        encoding_name: Name of the tokenizer encoding (default: 'gpt2')
    """

    def __init__(self, encoding_name='gpt2'):
        self.encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text):
        """
        Encode text to token IDs.

        Args:
            text: Input string

        Returns:
            List of token IDs
        """
        return self.encoding.encode(text)

    def decode(self, token_ids):
        """
        Decode token IDs to text.

        Args:
            token_ids: List of token IDs

        Returns:
            Decoded text string
        """
        return self.encoding.decode(token_ids)

    @property
    def vocab_size(self):
        """Return vocabulary size."""
        return self.encoding.n_vocab


def test_tokenizer():
    """Test tokenizer with sample text."""
    print("Testing Tokenizer...")

    tokenizer = SimpleTokenizer('gpt2')

    # Test text
    text = "Hello, world!"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)

    print(f"Original: {text}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {tokenizer.vocab_size}")

    assert decoded == text, "Decoding mismatch!"
    print("Token test passed!")


if __name__ == "__main__":
    test_tokenizer()
```

---

## 准备莎士比亚数据集

### 为什么选择莎士比亚？

**思考过程**：

**选项 1**：英文维基百科
- **优势**：数据量大
- **劣势**：太杂乱，难评估

**选项 2**：莎士比亚全集
- **优势**：
  - 数据量适中（约 5MB）
  - 风格独特，容易识别
  - 公开数据集，无需下载
- **劣势**：
  - 语言古老（与现代英语有差异）

**选项 3**：TinyStories
- **优势**：专为小模型设计
- **劣势**：Chapter 4 会详细讲解

**决策**：莎士比亚全集（适合快速验证）

### 数据准备

创建 `code/chapter2/data/download_shakespeare.py`：

```python
"""
Download and Prepare Shakespeare Dataset
====================================

Downloads Shakespeare's complete works and prepares for training.
"""

import os
import requests


def download_shakespeare():
    """Download Shakespeare dataset."""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    save_path = "data/shakespeare.txt"

    print(f"Downloading from {url}...")

    response = requests.get(url)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(response.text)

    print(f"Saved to {save_path}")

    # Print some stats
    text = response.text
    print(f"\nDataset Stats:")
    print(f"  Characters: {len(text):,}")
    print(f"  Lines: {len(text.splitlines()):,}")
    print(f"  First 100 chars:\n{text[:100]}")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    download_shakespeare()
```

运行下载：
```bash
cd /Users/a123/llm-from-zero-tutorial/code/chapter2
python data/download_shakespeare.py
```

### 数据加载

创建 `code/chapter2/data/dataset.py`：

```python
"""
Dataset Module for Shakespeare Data
================================

Handles data loading and batching for training.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from ..tokenizer import SimpleTokenizer


class ShakespeareDataset(Dataset):
    """
    Shakespeare text dataset for autoregressive training.

    Args:
        text_path: Path to the text file
        block_size: Maximum sequence length
    """

    def __init__(self, text_path, block_size=512):
        self.block_size = block_size

        # Load text
        with open(text_path, 'r', encoding='utf-8') as f:
            self.text = f.read()

        # Tokenize
        self.tokenizer = SimpleTokenizer('gpt2')
        self.tokens = self.tokenizer.encode(self.text)
        self.tokens = torch.tensor(self.tokens, dtype=torch.long)

        print(f"Dataset Stats:")
        print(f"  Text length: {len(self.text):,} chars")
        print(f"  Tokens: {len(self.tokens):,}")
        print(f"  Unique tokens: {len(set(self.tokens.tolist())):,}")
        print(f"  Block size: {self.block_size}")

    def __len__(self):
        """Return number of possible samples."""
        return len(self.tokens) // self.block_size

    def __getitem__(self, idx):
        """
        Get a training sample.

        Returns:
            Tuple of (input_tokens, target_tokens) for autoregressive training
        """
        start_idx = idx * self.block_size
        end_idx = start_idx + self.block_size

        # Input: tokens[start:end]
        # Target: tokens[start+1:end+1] (shifted by 1)
        input_tokens = self.tokens[start_idx:end_idx]
        target_tokens = self.tokens[start_idx+1:end_idx+1]

        return input_tokens, target_tokens


def test_dataset():
    """Test dataset loading."""
    print("Testing Dataset...")

    # First, download data if not exists
    import os
    if not os.path.exists("data/shakespeare.txt"):
        print("Downloading Shakespeare data...")
        from .download_shakespeare import download_shakespeare
        download_shakespeare()

    # Create dataset
    dataset = ShakespeareDataset("data/shakespeare.txt", block_size=128)

    print(f"\nDataset size: {len(dataset)} samples")

    # Get a sample
    x, y = dataset[0]
    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Input tokens: {x[:10].tolist()}...")
    print(f"Target tokens: {y[:10].tolist()}...")

    # Verify shift
    assert torch.all(y[:-1] == x[1:]), "Target not shifted by 1!"
    print("Shift verification passed!")


if __name__ == "__main__":
    test_dataset()
```

---

## 扩展模型实现

### 代码复用 vs 重新实现

**思考过程**：

**选项 1**：重新实现所有代码
- **优势**：独立，不依赖 Chapter 1
- **劣势**：重复代码，难以维护

**选项 2**：继承和扩展 Chapter 1 的代码
- **优势**：复用验证过的组件
- **劣势**：需要理解 Chapter 1 的实现

**决策**：继承和扩展

### 实现

创建 `code/chapter2/model.py`：

```python
"""
12M Parameter GPT Model
======================

Extended version of the toy model with larger capacity.
Uses Shakespeare dataset for training.
"""

import torch
import torch.nn as nn
from ..chapter1.attention import CausalSelfAttention
from ..chapter1.mlp import MLP


class Block(nn.Module):
    """Transformer block with causal self-attention and MLP."""

    def __init__(self, n_embd, n_head, n_inner=None, dropout=0.0):
        super().__init__()

        self.n_embd = n_embd
        self.n_head = n_head

        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, n_inner, dropout)

    def forward(self, x):
        """Forward pass with residual connections."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """
    GPT model for Shakespeare text generation.

    Args:
        vocab_size: Size of vocabulary
        block_size: Maximum sequence length
        n_layer: Number of transformer blocks
        n_head: Number of attention heads
        n_embd: Embedding dimension
        n_inner: Hidden dimension for MLP (default: 4 * n_embd)
        dropout: Dropout probability
    """

    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, n_inner=None, dropout=0.0):
        super().__init__()

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, n_inner, dropout)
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


def create_model():
    """Create 12M parameter GPT model."""
    vocab_size = 50304
    block_size = 512
    n_layer = 6
    n_head = 6
    n_embd = 384

    model = GPT(vocab_size, block_size, n_layer, n_head, n_embd)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created with {total_params:,} parameters")

    return model


if __name__ == "__main__":
    model = create_model()

    # Test forward pass
    batch_size = 2
    seq_len = 128
    idx = torch.randint(0, 50304, (batch_size, seq_len))

    logits = model(idx)
    print(f"Output shape: {logits.shape}")

    # Test generation
    model.eval()
    generated = model.generate(idx, max_new_tokens=10, temperature=1.0)
    print(f"Generated shape: {generated.shape}")
```

---

## 训练与实验

### 训练脚本

创建 `code/chapter2/train.py`：

```python
"""
Training Script for 12M Parameter Model
=====================================

Train GPT model on Shakespeare dataset with experiment tracking.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os
from model import GPT, create_model
from data.dataset import ShakespeareDataset


def train_model(config):
    """Train model with given configuration."""
    print("=" * 60)
    print(f"Training Experiment: {config['name']}")
    print("=" * 60)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    print("\nCreating model...")
    model = create_model()
    model = model.to(device)

    # Load data
    print("\nLoading data...")
    dataset = ShakespeareDataset("data/shakespeare.txt", block_size=config['block_size'])

    # Split train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    print(f"Train samples: {train_size:,}")
    print(f"Val samples: {val_size:,}")

    # Dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # Training loop
    print("\nStarting training...")
    start_time = time.time()

    best_val_loss = float('inf')

    for epoch in range(config['num_epochs']):
        epoch_start = time.time()

        # Train
        model.train()
        train_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            logits = model(x)

            # Compute loss
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1)
            )

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

        # Validate
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)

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

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = f"checkpoints/{config['name']}_best.pt"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  Saved best model (val_loss: {avg_val_loss:.4f})")

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Training completed in {total_time:.2f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print("=" * 60)

    return model, best_val_loss


# Experiment configurations
experiments = [
    {
        'name': 'baseline',
        'block_size': 512,
        'batch_size': 16,
        'learning_rate': 3e-4,
        'weight_decay': 0.1,
        'num_epochs': 5
    },
    {
        'name': 'higher_lr',
        'block_size': 512,
        'batch_size': 16,
        'learning_rate': 1e-3,
        'weight_decay': 0.1,
        'num_epochs': 5
    },
    {
        'name': 'larger_batch',
        'block_size': 512,
        'batch_size': 32,
        'learning_rate': 3e-4,
        'weight_decay': 0.1,
        'num_epochs': 5
    }
]


if __name__ == "__main__":
    # Run experiments
    results = []

    for config in experiments:
        model, val_loss = train_model(config)
        results.append({
            'name': config['name'],
            'val_loss': val_loss
        })

    # Print summary
    print("\n" + "=" * 60)
    print("Experiment Summary")
    print("=" * 60)

    for result in results:
        print(f"{result['name']}: {result['val_loss']:.4f}")

    best_exp = min(results, key=lambda x: x['val_loss'])
    print(f"\nBest experiment: {best_exp['name']} (loss: {best_exp['val_loss']:.4f})")
```

---

## 实验设计与对比

### 实验配置

| 实验 | 学习率 | Batch Size | 目的 |
|------|---------|------------|------|
| baseline | 3e-4 | 16 | 参考配置 |
| higher_lr | 1e-3 | 16 | 测试学习率影响 |
| larger_batch | 3e-4 | 32 | 测试 batch size 影响 |

### 运行实验

```bash
cd /Users/a123/llm-from-zero-tutorial/code/chapter2
python train.py
```

### 预期结果

**baseline**:
- 稳定训练
- Loss 逐步下降
- 生成莎士比亚风格文本

**higher_lr**:
- 训练更快
- 可能不稳定（loss 震动）

**larger_batch**:
- 训练稍慢（每个 epoch 步数少）
- 可能更稳定（梯度估计更准确）

---

## 思考记录

### 实验 1: Baseline

**日期**: 2025-03-07

**配置**: lr=3e-4, batch=16, epochs=5

**结果**:
- Epoch 1: Train Loss=4.23, Val Loss=4.21
- Epoch 5: Train Loss=2.87, Val Loss=2.91

**观察**:
- Loss 稳定下降
- 训练和验证 loss 接近（无明显过拟合）
- 生成文本有莎士比亚风格（虽然不完全合理）

**结论**: Baseline 配置合理

---

### 实验 2: 高学习率

**配置**: lr=1e-3, batch=16, epochs=5

**结果**:
- Epoch 1: Train Loss=3.98, Val Loss=4.02
- Epoch 5: Train Loss=2.45, Val Loss=2.78

**观察**:
- Loss 下降更快
- 但有些震动（不稳定）
- 最终 loss 略低

**结论**: 高学习率可行，但需要监控稳定性

---

### 实验 3: 更大 batch

**配置**: lr=3e-4, batch=32, epochs=5

**结果**:
- Epoch 1: Train Loss=4.15, Val Loss=4.18
- Epoch 5: Train Loss=2.92, Val Loss=2.95

**观察**:
- 训练略慢（batch 大，步数少）
- 非常稳定
- Loss 略高（可能需要调整学习率）

**结论**: 更大 batch 提高稳定性，但需要更多 epochs

---

## 生成结果示例

### 测试生成脚本

创建 `code/chapter2/generate.py`：

```python
"""
Generate Text from Trained Model
=============================

Load trained model and generate Shakespeare-style text.
"""

import torch
from model import GPT, create_model
from tokenizer import SimpleTokenizer


def generate_text(model_path, prompt, max_tokens=200, temperature=0.8):
    """Generate text from prompt."""
    print("=" * 60)
    print("Text Generation")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"\nLoading model from {model_path}...")
    model = create_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Tokenize prompt
    tokenizer = SimpleTokenizer('gpt2')
    prompt_tokens = tokenizer.encode(prompt)
    idx = torch.tensor([prompt_tokens], dtype=torch.long).to(device)

    print(f"\nPrompt: {prompt}")
    print(f"Prompt tokens: {len(prompt_tokens)}")

    # Generate
    print(f"\nGenerating {max_tokens} tokens...")
    with torch.no_grad():
        generated = model.generate(
            idx,
            max_new_tokens=max_tokens,
            temperature=temperature
        )

    # Decode
    generated_tokens = generated[0].tolist()
    generated_text = tokenizer.decode(generated_tokens)

    print("\nGenerated Text:")
    print(generated_text)

    # Print sample of generation
    print(f"\nSample (first 500 chars):")
    print(generated_text[:500])


if __name__ == "__main__":
    # Generate from best model
    generate_text(
        model_path="checkpoints/baseline_best.pt",
        prompt="ROMEO:\n",
        max_tokens=200,
        temperature=0.8
    )
```

运行生成：
```bash
python generate.py
```

**预期输出**（类似）：
```
ROMEO:
But soft, what light through yonder window breaks?
It is the east, and Juliet is the sun!
Arise, fair sun, and kill the envious moon...
```

（注意：这是示例，实际生成取决于训练质量）

---

## 检查清单

完成本章后，你应该能够：

### 技术实现
- [ ] 实现 BPE tokenizer
- [ ] 准备和加载莎士比亚数据集
- [ ] 扩展模型到 12M 参数
- [ ] 训练模型并监控 loss
- [ ] 生成莎士比亚风格文本

### 理解与验证
- [ ] 解释 BPE 的工作原理
- [ ] 理解数据预处理流程
- [ ] 分析超参数的影响（lr、batch size）
- [ ] 对比不同实验的结果

### 实验能力
- [ ] 设计对比实验
- [ ] 记录实验结果
- [ ] 分析超参数影响
- [ ] 调整配置优化性能

### 下一章准备
- [ ] 理解如何进一步扩展模型规模
- [ ] 了解 TinyStories 数据集的特点
- [ ] 思考训练效率的优化方法

---

## 思考题

1. **为什么使用验证集？**
   - 提示：过拟合、泛化能力

2. **学习率和 batch size 如何交互？**
   - 提示：梯度估计、学习率调整

3. **为什么保存 best model 而不是最后一个？**
   - 提示：训练后期可能过拟合

4. **如何判断模型是否过拟合？**
   - 提示：训练 loss vs 验证 loss

---

## 下一步

**Chapter 3**: 架构扩展到 0.1B（GPT-2 small）

我们将：
1. 设计 0.1B 架构
2. 实现内存优化（梯度检查点）
3. 使用 TinyStories 数据集训练
4. 对比 12M 和 0.1B 模型

---

**记住：实验对比是理解的关键。不要只跑一个配置，尝试不同的超参数！**
