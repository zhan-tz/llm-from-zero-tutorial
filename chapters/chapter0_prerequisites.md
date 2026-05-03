# Chapter 0: 环境准备与基础概念回顾

> **本章目标**：搭建开发环境，回顾必要的数学和编程基础，理解 LLM 的核心概念
>
> **预计时间**：2-4 小时
>
> **验证标准**：能运行 PyTorch，理解 attention 的数学推导，画出 LLM 架构图

---

## 📋 目录

1. [环境搭建](#环境搭建)
2. [基础概念回顾](#基础概念回顾)
   - [数学基础](#数学基础)
   - [深度学习基础](#深度学习基础)
3. [LLM 核心概念](#llm-核心概念)
   - [Tokenization](#tokenization)
   - [Embedding](#embedding)
   - [Attention 机制](#attention-机制)
4. [架构概览](#架构概览)
5. [检查清单](#检查清单)

---

## 环境搭建

### 为什么需要特定环境？

不同的 PyTorch 版本对 CUDA 的支持不同，某些特性需要特定版本。我们需要：
- **Python 3.8+**：支持最新 PyTorch 特性
- **PyTorch 2.0+**：更好的性能和编译优化
- **CUDA 11.8+**（如使用 GPU）：兼容最新 PyTorch

### 步骤 1：创建虚拟环境

```bash
# 使用 venv
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 或使用 conda
conda create -n llm-tutorial python=3.10
conda activate llm-tutorial
```

**思考记录**：
> 为什么用虚拟环境？
> - 隔离项目依赖，避免版本冲突
> - 可以轻松切换不同项目的环境
> - 方便复制和分享（requirements.txt）

### 步骤 2：安装 PyTorch

根据你的系统选择安装命令（访问 [pytorch.org](https://pytorch.org/get-started/locally/)）：

```bash
# CUDA 11.8（GPU 版本，推荐）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU 版本（没有 GPU 时使用）
pip install torch torchvision torchaudio
```

### 步骤 3：安装其他依赖

```bash
cd /path/to/llm-from-zero-tutorial
pip install -r requirements.txt
```

### 步骤 4：验证安装

创建 `code/chapter0/check_env.py`：

```python
"""环境检查脚本"""
import torch
import numpy as np

print("🔍 环境检查")
print("=" * 50)

# PyTorch 版本
print(f"✅ PyTorch version: {torch.__version__}")

# CUDA 可用性
if torch.cuda.is_available():
    print(f"✅ CUDA available: {torch.cuda.is_available()}")
    print(f"✅ CUDA version: {torch.version.cuda}")
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  CUDA not available (will use CPU)")

# 测试简单计算
x = torch.randn(3, 4)
y = torch.randn(4, 5)
z = x @ y
print(f"✅ Matrix multiplication works: {z.shape}")

print("=" * 50)
print("✅ 环境检查完成！")
```

运行检查：
```bash
python code/chapter0/check_env.py
```

---

## 基础概念回顾

### 数学基础

#### 矩阵乘法（Matrix Multiplication）

**为什么重要？** LLM 中的所有运算都是矩阵运算。理解矩阵乘法是理解 LLM 的基础。

**公式**：
$$ C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj} $$

**直观理解**：
- $A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$
- 结果 $C \in \mathbb{R}^{M \times N}$
- $A$ 的列数必须等于 $B$ 的行数

**PyTorch 示例**：
```python
import torch

A = torch.randn(2, 3)  # 2x3 矩阵
B = torch.randn(3, 4)  # 3x4 矩阵
C = A @ B              # 或 torch.mm(A, B)

print(C.shape)  # torch.Size([2, 4])
```

**思考记录**：
> 为什么矩阵乘法在 LLM 中如此重要？
> - **批量计算**：一次计算多个样本，利用 GPU 并行
> - **线性变换**：embedding、投影、线性层都是矩阵乘法
> - **效率**：GPU 专为矩阵运算优化，比循环快 1000x+

#### 梯度（Gradient）

**为什么重要？** 梯度告诉我们如何调整参数以降低 loss。

**公式**：
$$ \nabla f(x) = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n}\right] $$

**直观理解**：
- 梯度指向函数增长最快的方向
- 负梯度指向函数下降最快的方向
- 梯度下降：$x \leftarrow x - \eta \nabla f(x)$

**链式法则（Chain Rule）**：
$$ \frac{\partial f(g(x))}{\partial x} = \frac{\partial f}{\partial g} \cdot \frac{\partial g}{\partial x} $$

这是反向传播的基础！

#### Softmax 函数

**为什么重要？** 将 logits 转换为概率分布。

**公式**：
$$ \text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}} $$

**性质**：
- 输出在 $[0, 1]$ 之间
- 所有输出之和为 1
- 单调性：如果 $x_i > x_j$，则 $\text{softmax}(x_i) > \text{softmax}(x_j)$

**数值稳定性问题**：
```python
# 不稳定（可能溢出）
softmax_bad = torch.exp(x) / torch.exp(x).sum()

# 稳定（减去最大值）
softmax_good = torch.exp(x - x.max()) / torch.exp(x - x.max()).sum()
```

### 深度学习基础

#### 神经网络层

**Linear Layer（全连接层）**：
$$ y = xW^T + b $$

```python
import torch.nn as nn

# input_dim: 128, output_dim: 64
linear = nn.Linear(128, 64)
x = torch.randn(32, 128)  # batch_size=32
y = linear(x)
print(y.shape)  # torch.Size([32, 64])
```

**Embedding Layer（嵌入层）**：
$$ y = \text{embedding}[x] $$

```python
# vocab_size: 10000, embed_dim: 128
embedding = nn.Embedding(10000, 128)
x = torch.randint(0, 10000, (32, 16))  # batch=32, seq_len=16
y = embedding(x)
print(y.shape)  # torch.Size([32, 16, 128])
```

**思考记录**：
> 为什么用 embedding 而不是 one-hot？
> - One-hot：稀疏、维度大、无法表示语义
> - Embedding：稠密、低维、可以学习语义关系（如 king - man + woman = queen）

#### Loss Functions

**Cross-Entropy Loss（分类任务）**：
$$ \mathcal{L} = -\sum_{i=1}^{C} y_i \log(\hat{y}_i) $$

其中 $y_i$ 是真实标签（one-hot），$\hat{y}_i$ 是预测概率。

```python
# logits: (batch, vocab_size)
# targets: (batch,)
loss_fn = nn.CrossEntropyLoss()

logits = torch.randn(32, 10000)  # vocab_size=10000
targets = torch.randint(0, 10000, (32,))
loss = loss_fn(logits, targets)
```

---

## LLM 核心概念

### Tokenization

**什么是 Tokenization？**
将文本转换为模型可处理的数字序列。

**为什么需要？**
- 模型无法直接处理文本字符串
- 需要统一的数值表示

**常见方法**：

1. **Word-level（词级别）**：
   - 每个词是一个 token
   - 问题：词汇表太大、OOV（out of vocabulary）问题

2. **Character-level（字符级别）**：
   - 每个字符是一个 token
   - 问题：序列太长、缺少语义

3. **Subword-level（子词级别）- 推荐**：
   - BPE（Byte Pair Encoding）
   - WordPiece
   - SentencePiece
   - 平衡了词汇表大小和语义表达

**BPE 工作原理**：

```
原始文本: "hug hug hug pug pug pug"

步骤 1: 字符级别
['h', 'u', 'g', ' ', 'p', 'u', 'g', ...]

步骤 2: 统计频率，合并最频繁的对
'ug' 出现 6 次 → 合并为 'ug'

步骤 3: 重复
['hug', ' ', 'pug', ' ', ...]

最终词汇表: ['h', 'u', 'g', ' ', 'p', 'ug', 'hug', 'pug']
```

**代码示例**（使用 tiktoken，GPT 的 tokenizer）：
```python
import tiktoken

# 加载 GPT-2 tokenizer
enc = tiktoken.get_encoding("gpt2")

text = "Hello, world!"
tokens = enc.encode(text)
print(f"Tokens: {tokens}")
print(f"Decoded: {enc.decode(tokens)}")

# 查看词汇表大小
print(f"Vocab size: {enc.n_vocab}")
```

### Embedding

**什么是 Embedding？**
将离散的 token ID 映射为连续的向量表示。

**为什么需要？**
- 捕捉语义关系
- 相似词的 embedding 接近
- 可以进行向量运算（类比推理）

**直观理解**：
```
Token ID → Embedding Vector
"cat"    → [0.1, -0.2, 0.5, ...]
"dog"    → [0.2, -0.1, 0.4, ...]
"car"    → [-0.5, 0.8, -0.2, ...]
```

**代码示例**：
```python
import torch.nn as nn

# vocab_size: 10000, embed_dim: 768
embedding = nn.Embedding(10000, 768)

# 随机初始化
print(f"Embedding shape: {embedding.weight.shape}")  # (10000, 768)

# 查找特定词的 embedding
cat_embedding = embedding(torch.tensor([1234]))
print(cat_embedding.shape)  # (1, 768)
```

### Attention 机制

**这是 LLM 的核心！**

#### 为什么需要 Attention？

**问题**：RNN/LSTM 的局限性
- 序列必须从头到尾处理
- 长距离依赖难以捕捉
- 无法并行计算

**解决方案**：Attention 机制
- 直接建模任意位置之间的关系
- 可以并行计算（矩阵运算）
- 显式捕捉依赖关系

#### Self-Attention 原理

**直观理解**：
- 给定一个句子，每个词需要关注其他词
- "The cat sat on the mat"
- "cat" 应该关注 "sat"（动作）、"mat"（位置）

**数学推导**：

给定输入序列 $X \in \mathbb{R}^{n \times d}$（n 个 token，每个 d 维）

1. **计算 Query、Key、Value**：
   $$ Q = XW_Q, \quad K = XW_K, \quad V = XW_V $$
   其中 $W_Q, W_K, W_V \in \mathbb{R}^{d \times d_k}$

2. **计算 Attention Scores**：
   $$ \text{scores} = QK^T $$
   - $QK^T \in \mathbb{R}^{n \times n}$
   - $\text{scores}_{ij}$ 表示第 $i$ 个 token 对第 $j$ 个 token 的关注度

3. **缩放（防止梯度消失）**：
   $$ \text{scores} = \frac{QK^T}{\sqrt{d_k}} $$

4. **Softmax 归一化**：
   $$ \text{attention\_weights} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) $$
   - 每行和为 1（概率分布）

5. **加权求和**：
   $$ \text{output} = \text{attention\_weights} \cdot V $$

**完整公式**：
$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$

#### Multi-Head Attention

**为什么多头？**
- 单个 attention 头只能捕捉一种关系模式
- 多个头可以同时捕捉不同的关系（语法、语义、指代等）

**公式**：
$$ \text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O $$
其中 $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$

**代码示例**：
```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.n_embd = n_embd

        # 确保 n_embd 能被 n_head 整除
        assert n_embd % n_head == 0

        self.head_dim = n_embd // n_head

        # Q, K, V 投影
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)

        # 输出投影
        self.c_proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        """
        x: (batch, seq_len, n_embd)
        """
        batch, seq_len, _ = x.shape

        # 计算 Q, K, V
        qkv = self.c_attn(x)  # (batch, seq_len, 3 * n_embd)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # 重塑为多头形式
        # (batch, n_head, seq_len, head_dim)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # 计算 attention
        # (batch, n_head, seq_len, seq_len)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)

        # 加权求和
        # (batch, n_head, seq_len, head_dim)
        output = attn_weights @ v

        # 合并多头
        # (batch, seq_len, n_embd)
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)

        # 输出投影
        output = self.c_proj(output)

        return output

# 测试
n_embd = 768
n_head = 12
mha = MultiHeadAttention(n_embd, n_head)

x = torch.randn(2, 16, n_embd)  # batch=2, seq_len=16
output = mha(x)
print(f"Output shape: {output.shape}")  # (2, 16, 768)
```

#### Causal Attention（因果注意力）

**为什么需要？**
- LLM 是自回归的（autoregressive）
- 生成下一个 token 时只能看到之前的 token
- 不能"偷看"未来信息

**实现方法**：添加 causal mask

```python
def causal_mask(size):
    """创建因果掩码矩阵"""
    # 上三角为 -inf，下三角（含对角线）为 0
    mask = torch.triu(torch.ones(size, size) * float('-inf'), diagonal=1)
    return mask

# 使用示例
size = 5
mask = causal_mask(size)
"""
tensor([[ 0., -inf, -inf, -inf, -inf],
        [ 0.,   0., -inf, -inf, -inf],
        [ 0.,   0.,   0., -inf, -inf],
        [ 0.,   0.,   0.,   0., -inf],
        [ 0.,   0.,   0.,   0.,   0.]])
"""
```

**在 attention 中应用**：
```python
# 在 softmax 之前加上 mask
scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

# 添加 causal mask
if mask is not None:
    scores = scores.masked_fill(mask == float('-inf'), float('-inf'))

# 然后 softmax
attn_weights = torch.softmax(scores, dim=-1)
```

---

## 架构概览

### GPT 架构图

```
输入文本
    ↓
[Tokenization] → Token IDs
    ↓
[Embedding Layer] → Embedded Tokens (batch, seq_len, n_embd)
    ↓
[Position Encoding] → + Position Info
    ↓
[Transformer Block] × n_layers
    ├─ [Layer Norm]
    ├─ [Causal Multi-Head Attention]
    ├─ [Residual Connection] (+)
    ├─ [Layer Norm]
    ├─ [Feed-Forward Network (MLP)]
    └─ [Residual Connection] (+)
    ↓
[Final Layer Norm]
    ↓
[Output Projection] → Logits (batch, seq_len, vocab_size)
    ↓
[Softmax] → Probabilities (可选，训练时直接用 logits 计算 loss)
```

### 关键超参数

| 超参数 | 含义 | 典型值 |
|--------|------|--------|
| `vocab_size` | 词汇表大小 | 50000-100000 |
| `block_size` | 最大上下文长度 | 1024-4096 |
| `n_layer` | Transformer 层数 | 6-24 |
| `n_head` | 注意力头数 | 6-12 |
| `n_embd` | 嵌入维度 | 256-1024 |
| `n_inner` | MLP 隐藏层维度 | 4*n_embd |

### 内存与参数量估计

**参数量计算**：
- Embedding: `vocab_size × n_embd`
- 每层 attention: `4 × n_embd × n_embd` (Q, K, V, O)
- 每层 MLP: `2 × n_embd × n_inner + n_inner` (两个线性层)
- Layer Norm: 每层 `2 × n_embd` (scale, bias)

**示例：0.1B 模型**
```
Embedding: 50000 × 768 = 38.4M
12 Layers × (Attention + MLP): 12 × 46M = 552M
Total: ~590M ≈ 0.59B (注意：实际参数量可能略少)
```

**显存需求**（训练时）：
- 模型权重：~230 MB (FP16)
- 梯度：~230 MB
- 优化器状态：~690 MB (AdamW: 2× 梯度 + 2× 权重的一阶矩 + 2× 权重的二阶矩)
- 激活值：取决于 batch size 和序列长度
- 总计：~1.5-2 GB (batch_size=32, seq_len=1024)

---

## 检查清单

完成本章后，你应该能够：

### 环境与工具
- [ ] 成功安装 PyTorch 并运行 `check_env.py`
- [ ] 了解 GPU/CPU 的区别，知道如何切换
- [ ] 能使用 tiktoken 进行文本 tokenization

### 数学基础
- [ ] 手动计算 2×3 和 3×4 矩阵的乘法
- [ ] 理解 softmax 的作用和数值稳定性问题
- [ ] 解释链式法则在反向传播中的作用

### LLM 核心概念
- [ ] 解释 BPE 的工作原理
- [ ] 理解 embedding 的作用和优势
- [ ] 推导 self-attention 的数学公式
- [ ] 手动计算 2 个 token 的 attention weights

### 架构理解
- [ ] 画出 GPT 的完整架构图
- [ ] 解释 causal mask 的作用
- [ ] 理解多头 attention 的优势
- [ ] 估算一个模型的参数量和显存需求

### 代码能力
- [ ] 用 PyTorch 实现 linear layer
- [ ] 用 PyTorch 实现 embedding layer
- [ ] 用 PyTorch 实现 self-attention
- [ ] 添加 causal mask 到 attention

---

## 思考题

1. **为什么需要除以 $\sqrt{d_k}$？**
   - 提示：考虑向量点积的方差

2. **为什么用 residual connection？**
   - 提示：考虑梯度消失问题

3. **BPE 的词汇表大小如何选择？**
   - 太小会有什么问题？
   - 太大会有什么问题？

4. **如果不用 causal mask，会有什么后果？**
   - 对训练会有什么影响？
   - 对生成会有什么影响？

---

## 下一步

**Chapter 1**: 从零实现 1M 参数玩具模型

我们将把本章的理论转化为可运行的代码，从最简单的模型开始，逐步理解每个组件的作用。

---

**记住：理论只是开始，实践才能带来真正的理解。**
