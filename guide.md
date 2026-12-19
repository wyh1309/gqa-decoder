# Minimal Decoder

## 项目目标

手写一个最小 Decoder，理解 causal self-attention、KV cache，以及全量路径和增量路径的一致性。

## 规格

- vocab size: 128
- d_model: 64
- layer: 2
- heads: 4
- head_dim: 16
- max_len: 128

## 验收

1. 全量最后位置 logits 与增量最后一步 logits 的 max abs diff < 1e-5。
2. 贪心生成 20 token，并与每一步全量重算结果一致。
3. 只使用 CPU 版 PyTorch，模型接口和 cache 形状符合 `model.py` 注释。

## 运行

```bash
source .venv/bin/activate
python test_consistency.py
```

## 复盘

1. 
2. 
3. 
