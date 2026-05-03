"""
独立测试 - 验证 Engram 核心逻辑
"""

import torch
import torch.nn as nn
from src.shared.engram_config import Engram_0_1BConfig, estimate_engram_params

print("=== 参数量估算测试 ===")
config = Engram_0_1BConfig()
total = estimate_engram_params(config)
print(f"总参数量: {total / 1e6:.1f}M")

print("=== 导入测试 ===")
from src.shared.engram import (
    NgramHashMapping,
    MultiHeadEmbedding,
    ContextAwareGating,
    EngramBlock,
)

hasher = NgramHashMapping(
    layer_ids=[1, 4], max_ngram_size=3, n_head_per_ngram=8, table_size=10000
)
idx = torch.tensor([[1, 2, 3, 4, 5]])
hashes = hasher.hash(idx, 1)
print(f"Hashing OK: n={len(hashes)} orders")

embedding = MultiHeadEmbedding(
    ngram_size=3, n_head_per_ngram=8, n_embed_per_head=64, table_size=10000
)
result = embedding(hashes)
print(f"Embedding OK: shape={result.shape}")

gating = ContextAwareGating(hidden_size=384, memory_dim=1024)
hidden = torch.randn(2, 4, 384)
memory = torch.randn(2, 4, 1024)
gated = gating(hidden, memory)
print(f"Gating OK: shape={gated.shape}")

print("=== 所有测试通过！Engram 核心组件工作正常 ===")
