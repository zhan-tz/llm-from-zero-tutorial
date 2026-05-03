#!/usr/bin/env python3
"""
修复测试 - 使用正确的属性访问方式
"""

import sys
import torch

# 测试核心组件导入
print("=== 1. 核心组件测试 ===")
try:
    from src.shared.engram_config import (
        EngramConfig,
        Engram_0_1BConfig,
        estimate_engram_params,
    )

    config = Engram_0_1BConfig()
    print(f"EngramConfig 创建成功: ngram_size={config.ngram_size}")
except ImportError as e:
    print(f"导入失败: {e}")
    sys.exit(1)

try:
    from src.shared.engram import (
        NgramHashMapping,
        MultiHeadEmbedding,
        ContextAwareGating,
        EngramBlock,
    )

    print("Engram 核心组件导入成功")
except ImportError as e:
    print(f"组件导入失败: {e}")
    sys.exit(1)

print("=== 2. 测试配置属性访问 ===")
config = Engram_0_1BConfig()
print(f"ngram_size={config.ngram_size}")
print(f"ngram_orders={config.ngram_orders}")
print(f"total_memory_dim={config.total_memory_dim}")
print()

print("=== 3. 测试 EngramBlock 创建 ===")
from src.shared.engram import EngramBlock

block = EngramBlock(config, 1)
print(f"EngramBlock 创建成功")

print("=== 4. 测试完整流程 ===")
from src.part6_engram.model_fixed import create_engram_0_1b_fixed

model = create_engram_0_1b_fixed()
print(f"模型创建成功")

# 测试前向传播
idx = torch.randint(0, 32000, (2, 8))
logits, loss = model(idx)
print(f"Forward: {logits.shape}, Loss: {loss}")

# 测试参数量
total = sum(p.numel() for p in model.parameters())
print(f"Total params: {total / 1e6:.1f}M")

# 测试生成
generated = model.generate(idx, max_new_tokens=3, temperature=1.0, top_k=40)
print(f"Generate: {generated.shape}")

print("=== 所有测试通过！===")
