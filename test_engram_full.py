#!/usr/bin/env python3
"""
完整测试 Engram 模型
"""

import sys
import torch

# 测试导入
print("=== 1. 测试导入 ===")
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
    from src.part6_engram import Engram, create_engram_0_1b_fixed

    print("Engram 模型导入成功")
except ImportError as e:
    print(f"模型导入失败: {e}")
    sys.exit(1)

print("=== 2. 测试模型创建 ===")
try:
    from src.part6_engram import create_engram_0_1b_fixed

    model = create_engram_0_1b_fixed()
    print(f"模型创建成功: {type(model).__name__}")
except Exception as e:
    print(f"模型创建失败: {e}")
    sys.exit(1)

print("=== 3. 测试前向传播 ===")
try:
    model = create_engram_0_1b_fixed()
    idx = torch.randint(0, 32000, (2, 8))
    print(f"输入形状: {idx.shape}")

    logits, loss = model(idx)
    print(f"Logits形状: {logits.shape}")
    print(f"Loss: {loss}")

    assert logits.shape == (2, 8, 32000), f"形状不匹配"
except Exception as e:
    print(f"前向传播失败: {e}")
    sys.exit(1)

print("=== 4. 测试生成 ===")
try:
    model = create_engram_0_1b_fixed()
    idx = torch.randint(0, 32000, (1, 4))
    print(f"输入: {idx.shape}")

    generated = model.generate(idx, max_new_tokens=3, temperature=1.0, top_k=40)
    print(f"生成形状: {generated.shape}")

    assert generated.shape == (1, 7, 32000), f"生成形状不匹配"
except Exception as e:
    print(f"生成失败: {e}")
    sys.exit(1)

print("=== 所有测试通过！===")
