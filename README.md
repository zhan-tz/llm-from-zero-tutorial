# LLM from Zero Tutorial - 完整代码实现

从零开始实现大语言模型的完整教程，包含所有章节的代码实现。

## 📚 项目概述

本项目包含从1M参数到124M参数的GPT模型完整实现，涵盖数据处理、模型训练、文本生成等所有环节。

### 模型规模

| 章节 | 模型 | 参数量 | 用途 |
|-----|------|--------|------|
| Chapter 1 | 玩具模型 | ~14M | 验证架构 |
| Chapter 2 | Shakespeare模型 | ~49M | 文本生成 |
| Chapter 3 | GPT-2 Small | ~124M | 标准架构 |
| Chapter 4 | TinyStories模型 | ~124M | 故事生成 |

## 🚀 快速开始

### 1. 环境检查

```bash
# 检查环境是否满足要求
python3 code/chapter0/check_env.py
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 准备数据

```bash
# 下载并处理TinyStories数据
cd /Users/a123/Desktop/ObsidianVault/llm-from-zero-tutorial
python3 code/chapter4/download_data.py
python3 code/chapter4/data_processor.py
```

### 4. 训练模型

```bash
# 训练Chapter 1玩具模型（快速验证）
python3 code/chapter1/train.py

# 训练Chapter 2 Shakespeare模型（49M参数）
python3 code/chapter2/train.py

# 训练Chapter 5 GPT-2模型（124M参数）
python3 code/chapter5/train.py
```

### 5. 生成文本

```bash
# 使用训练好的模型生成文本
python3 code/chapter2/generate.py
python3 code/chapter6/generate.py
```

## 📁 项目结构

```
llm-from-zero-tutorial/
├── code/
│   ├── chapter0/          # 环境检查
│   │   └── check_env.py
│   ├── chapter1/          # 1M玩具模型
│   │   ├── attention.py   # 注意力机制
│   │   ├── mlp.py         # 前馈网络
│   │   ├── block.py       # Transformer块
│   │   ├── gpt.py         # GPT模型
│   │   ├── train.py       # 训练脚本
│   │   └── test.py        # 测试脚本
│   ├── chapter2/          # 49M Shakespeare模型
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── generate.py
│   │   ├── tokenizer.py
│   │   └── data/
│   ├── chapter3/          # 124M GPT-2架构
│   │   ├── model.py
│   │   └── config.py
│   ├── chapter4/          # 数据处理
│   │   ├── download_data.py
│   │   ├── data_processor.py
│   │   └── dataset.py
│   ├── chapter5/          # 完整训练
│   │   ├── train.py
│   │   └── lr_schedule.py
│   ├── chapter6/          # 文本生成
│   │   └── generate.py
│   ├── chapter7/          # 性能优化
│   │   └── optimize.py
│   └── chapter8/          # 研究工具
│       ├── experiment.py
│       └── analysis.py
├── data/                  # 数据目录
│   ├── shakespeare.txt
│   ├── tinystories/
│   └── processed/
├── checkpoints/           # 模型检查点
├── chapters/              # 教程文档
└── requirements.txt       # 依赖列表
```

## 🔧 主要功能

### Chapter 0: 环境检查
- ✅ Python版本检查
- ✅ PyTorch安装验证
- ✅ GPU/MPS支持检测
- ✅ 依赖完整性检查

### Chapter 1: 玩具模型（14M参数）
- ✅ Multi-head Causal Self-Attention
- ✅ MLP with GELU activation
- ✅ Transformer Block with Pre-LN
- ✅ 完整GPT模型
- ✅ 训练循环
- ✅ 自动测试

### Chapter 2: Shakespeare模型（49M参数）
- ✅ 扩展模型架构
- ✅ Shakespeare数据集
- ✅ GPT-2 Tokenizer
- ✅ 实验对比框架
- ✅ 文本生成

### Chapter 3: GPT-2架构（124M参数）
- ✅ 标准GPT-2 Small架构
- ✅ 灵活配置系统
- ✅ 多种规模支持（small/medium/large/xl）
- ✅ 参数量估算工具

### Chapter 4: 数据处理
- ✅ TinyStories数据集下载
- ✅ 高效数据预处理
- ✅ 二进制格式存储
- ✅ PyTorch Dataset/DataLoader
- ✅ 自动train/val分割

### Chapter 5: 完整训练
- ✅ Cosine learning rate schedule
- ✅ Gradient accumulation
- ✅ Mixed precision training
- ✅ TensorBoard logging
- ✅ Checkpoint saving/loading
- ✅ Evaluation loop
- ✅ Gradient clipping

### Chapter 6: 文本生成
- ✅ Temperature sampling
- ✅ Top-k sampling
- ✅ Top-p (nucleus) sampling
- ✅ 批量生成
- ✅ 生成时间统计

### Chapter 7: 性能优化
- ✅ torch.compile支持
- ✅ Inference benchmarking
- ✅ 吞吐量分析
- ✅ 设备优化

### Chapter 8: 研究工具
- ✅ 实验管理
- ✅ 配置跟踪
- ✅ 结果记录
- ✅ 模型分析

## 💻 使用示例

### 训练自定义模型

```python
from code.chapter5.train import TrainerConfig, train

config = TrainerConfig(
    batch_size=8,
    gradient_accumulation_steps=4,
    max_steps=10000,
    learning_rate=3e-4,
    warmup_steps=100,
    eval_interval=500,
    checkpoint_dir="my_checkpoints",
)

model = train(config)
```

### 生成文本

```python
from code.chapter6.generate import generate_text
from code.chapter3.model import create_gpt2_small
from code.chapter4.data_processor import SimpleTokenizer

model = create_gpt2_small()
tokenizer = SimpleTokenizer('gpt2')

text, time = generate_text(
    model,
    tokenizer,
    prompt="Once upon a time",
    max_new_tokens=100,
    temperature=0.8,
    top_k=40,
    top_p=0.95
)

print(text)
```

### 分析模型

```python
from code.chapter8.analysis import analyze_model
from code.chapter3.model import create_gpt2_small

model = create_gpt2_small()
analysis = analyze_model(model)

print(f"Total parameters: {analysis['total_params']:,}")
for layer_name, stats in analysis['layers'].items():
    print(f"{layer_name}: mean={stats['mean']:.6f}, std={stats['std']:.6f}")
```

## 🎯 训练建议

### M系列Mac（Apple Silicon）
- ✅ 支持MPS训练（比CPU快2-3倍）
- 建议batch_size: 4-16
- 124M模型训练1-2小时可得到初步结果

### NVIDIA GPU
- 支持CUDA训练
- 建议batch_size: 16-32
- 可使用混合精度训练加速

### CPU
- 训练较慢，建议仅用于测试
- batch_size: 1-4

## 📊 预期训练时间

### Chapter 1: 玩具模型（14M参数）
- CPU: ~2分钟/epoch
- MPS: ~1分钟/epoch
- 建议: 10 epochs

### Chapter 2: Shakespeare（49M参数）
- CPU: ~3分钟/epoch
- MPS: ~1.5分钟/epoch
- 建议: 50-100 epochs（可看到流畅文本）

### Chapter 5: GPT-2（124M参数）
- CPU: ~10分钟/epoch
- MPS: ~4分钟/epoch
- 建议: 1000+ steps

## 🐛 故障排除

### 导入错误
```bash
# 确保在项目根目录运行
cd /Users/a123/Desktop/ObsidianVault/llm-from-zero-tutorial
python3 code/chapter1/test.py
```

### 内存不足
- 减小batch_size
- 减小block_size
- 使用gradient_accumulation_steps

### 训练不收敛
- 检查learning_rate（建议1e-4到1e-3）
- 增加warmup_steps
- 检查梯度裁剪（grad_clip=1.0）

## 📖 学习路径

1. **Chapter 0**: 运行环境检查，确保所有依赖已安装
2. **Chapter 1**: 理解基础架构，运行测试
3. **Chapter 2**: 训练Shakespeare模型，观察文本生成
4. **Chapter 3**: 学习GPT-2标准架构
5. **Chapter 4**: 了解数据处理流程
6. **Chapter 5**: 掌握完整训练技巧
7. **Chapter 6**: 实验不同生成策略
8. **Chapter 7-8**: 性能优化和研究工具

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可

MIT License

---

**Happy Training! 🎉**

如有问题，请检查各章节的README或运行测试脚本。
