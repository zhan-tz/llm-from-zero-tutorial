# Chapter 4: 数据处理与 TinyStories 数据集

> **本章目标**：深入理解 TinyStories 数据集，实现高效的数据处理 pipeline
>
> **预计时间**：4-6 小时

---

## TinyStories 数据集分析

### 数据集特点

**设计目标**：
- 专为小模型设计（< 10M 参数）
- 高质量、语法正确的短篇故事
- 词汇简单，便于学习

**统计信息**：
- 训练样本：~2M 个故事
- 词汇量：~50,000 tokens
- 平均长度：~100 tokens/故事
- 最长故事：~500 tokens

**为什么适合小模型？**
- 词汇受限（OOV 少）
- 句式简单（易学）
- 上下文短（1024 token 足够）

---

## 数据预处理 Pipeline

### 标准流程

```
1. 下载原始数据
   ↓
2. Tokenization (BPE)
   ↓
3. Chunking (固定长度)
   ↓
4. Binarization (保存为二进制)
   ↓
5. Shuffling (随机化)
   ↓
6. Splitting (train/val/test)
```

### 实现

创建 `code/chapter4/data_processor.py`：

```python
"""
Data Processor for TinyStories
===========================

Efficient pipeline for preprocessing TinyStories dataset.
"""

import torch
import json
from tqdm import tqdm
from ..tokenizer import SimpleTokenizer


def process_tinystories(input_path, output_path, block_size=1024):
    """
    Process TinyStories dataset and save to binary format.

    Args:
        input_path: Path to raw TinyStories data
        output_path: Path to save processed data
        block_size: Maximum sequence length
    """
    print("Loading data...")
    with open(input_path, 'r', encoding='utf-8') as f:
        stories = [json.loads(line) for line in f]

    print(f"Loaded {len(stories):,} stories")

    tokenizer = SimpleTokenizer('gpt2')

    print("Tokenizing...")
    all_tokens = []
    for story in tqdm(stories):
        text = story['text']
        tokens = tokenizer.encode(text)
        all_tokens.extend(tokens)

    print(f"Total tokens: {len(all_tokens):,}")

    print("Chunking...")
    chunks = []
    for i in range(0, len(all_tokens) - block_size, block_size):
        chunk = all_tokens[i:i + block_size]
        if len(chunk) == block_size:
            chunks.append(chunk)

    print(f"Created {len(chunks):,} chunks of length {block_size}")

    print("Saving to binary...")
    tensor = torch.tensor(chunks, dtype=torch.long)
    torch.save(tensor, output_path)

    print(f"Saved to {output_path}")
    print(f"Shape: {tensor.shape}")


if __name__ == "__main__":
    process_tinystories(
        "data/TinyStories_all_data.txt",
        "data/tinystories_processed.pt",
        block_size=1024
    )
```

---

## 数据质量检查

### 可视化

```python
"""
Data Analysis and Visualization
============================

Analyze TinyStories dataset characteristics.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np


def analyze_data(data_path):
    """Analyze processed TinyStories data."""
    data = torch.load(data_path)

    print(f"Data shape: {data.shape}")
    print(f"Total samples: {len(data):,}")

    # Token distribution
    tokens = data.flatten().numpy()

    print(f"\nToken Statistics:")
    print(f"  Unique tokens: {len(set(tokens)):,}")
    print(f"  Mean: {tokens.mean():.2f}")
    print(f"  Std: {tokens.std():.2f}")
    print(f"  Min: {tokens.min()}")
    print(f"  Max: {tokens.max()}")

    # Plot distribution
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.hist(tokens, bins=100)
    plt.title("Token Distribution")
    plt.xlabel("Token ID")
    plt.ylabel("Frequency")

    plt.subplot(1, 2, 2)
    lengths = (data != 0).sum(dim=1).numpy()
    plt.hist(lengths, bins=50)
    plt.title("Story Length Distribution")
    plt.xlabel("Length (tokens)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("data/tinystories_analysis.png")
    print("\nSaved analysis plots to data/tinystories_analysis.png")


if __name__ == "__main__":
    analyze_data("data/tinystories_processed.pt")
```

---

## 检查清单

- [ ] 下载 TinyStories 数据集
- [ ] 实现数据预处理 pipeline
- [ ] 分析数据统计信息
- [ ] 可视化数据分布
- [ ] 理解数据特点

---

## 思考题

1. **为什么数据集大小重要？**
   - 提示：过拟合、泛化能力

2. **Chunking 会丢失信息吗？**
   - 提示：上下文截断、数据效率

3. **如何评估数据质量？**
   - 提示：分布、异常值、覆盖范围
