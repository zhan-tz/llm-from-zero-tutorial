# Chapter 6: 生成与评估方法

> **本章目标**：实现文本生成和模型评估方法
>
> **预计时间**：3-4 小时

---

## 文本生成

### 采样策略

#### 1. Greedy Sampling

```python
def greedy_sample(logits):
    """Always select the most probable token."""
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.argmax(probs, dim=-1, keepdim=True)
    return next_token
```

**优势**：确定性强，容易重复
**劣势**：缺乏多样性

#### 2. Top-k Sampling

```python
def topk_sample(logits, k=50):
    """Sample from top-k most probable tokens."""
    v, _ = torch.topk(logits, k)
    logits[logits < v[:, [-1]]] = -float('Inf')
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token
```

**优势**：平衡确定性和多样性
**劣势**：需要调参 k

#### 3. Nucleus (Top-p) Sampling

```python
def nucleus_sample(logits, p=0.9):
    """Sample from smallest set of tokens with cumulative probability >= p."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

    sorted_indices_to_remove = cumulative_probs > p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    logits[indices_to_remove] = -float('Inf')

    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token
```

**优势**：自适应 k，动态选择
**劣势**：实现稍复杂

#### 4. Temperature Scaling

```python
def temperature_sample(logits, temperature=1.0):
    """Scale logits by temperature before sampling."""
    scaled_logits = logits / temperature
    probs = torch.softmax(scaled_logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token
```

**效果**：
- temperature < 1.0：更保守，更确定性
- temperature > 1.0：更多样，更随机
- temperature = 1.0：标准采样

---

## 模型评估

### 1. Perplexity

```python
def compute_perplexity(model, dataloader, device):
    """Compute perplexity on a dataset."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                reduction='sum'
            )
            total_loss += loss.item()
            total_tokens += y.numel()

    ppl = math.exp(total_loss / total_tokens)
    return ppl
```

### 2. Zero-shot Evaluation

```python
def zero_shot_evaluation(model, task_data, device):
    """
    Evaluate model on zero-shot tasks.

    Args:
        model: Trained model
        task_data: Dictionary of task names and their data
        device: Device to run on

    Returns:
        Dictionary of task names to accuracy
    """
    results = {}

    for task_name, examples in task_data.items():
        correct = 0
        total = 0

        for example in examples:
            prompt = example['prompt']
            target = example['answer']

            # Tokenize and generate
            tokenizer = SimpleTokenizer('gpt2')
            prompt_tokens = tokenizer.encode(prompt)
            idx = torch.tensor([prompt_tokens], dtype=torch.long).to(device)

            with torch.no_grad():
                generated = model.generate(idx, max_new_tokens=1, temperature=0.0)

            generated_tokens = generated[0, len(prompt_tokens):].tolist()
            generated_text = tokenizer.decode(generated_tokens)

            if generated_text.strip() == target:
                correct += 1
            total += 1

        accuracy = correct / total
        results[task_name] = accuracy
        print(f"{task_name}: {accuracy:.2%}")

    return results
```

---

## 检查清单

- [ ] 实现多种采样策略
- [ ] 计算 perplexity
- [ ] 执行 zero-shot 评估
- [ ] 对比不同采样方法
- [ ] 评估模型质量

---

## 思考题

1. **如何选择合适的 temperature？**
   - 提示：创造性 vs 连贯性

2. **Perplexity 的含义是什么？**
   - 提示：预测不确定性、模型质量

3. **Zero-shot 评估为什么重要？**
   - 提示：泛化能力、下游任务
