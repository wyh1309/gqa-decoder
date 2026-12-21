"""CPU 一致性检查，运行 python test_consistency.py。"""

import torch

from model import TinyDecoder


TOLERANCE = 1e-5


def check_logits(full_logits, step_logits, label):
    """比较同一位置的两份词表分数，并报告最大绝对误差。"""
    assert full_logits.shape == step_logits.shape, label
    assert torch.isfinite(full_logits).all(), label
    assert torch.isfinite(step_logits).all(), label
    diff = (full_logits - step_logits).abs().max().item()
    assert diff < TOLERANCE, f"{label}: max abs diff={diff:.8g}"
    return diff


def check_cache(model, cache, length):
    """每个 Block 都应保存一份包含 length 个位置的 K/V。"""
    assert len(cache) == model.n_layer
    expected_shape = (model.n_head, length, model.head_dim)
    for layer_cache in cache:
        assert len(layer_cache) == 2
        for tensor in layer_cache:
            assert tuple(tensor.shape) == expected_shape
            assert torch.isfinite(tensor).all()


def check_full_vs_incremental(model):
    """覆盖单 token、示例句子、随机序列和最大长度。"""
    sequences = [
        torch.tensor([5]),
        torch.tensor([5, 12, 3, 8]),
        torch.randint(model.vocab_size, (17,)),
        torch.randint(model.vocab_size, (model.max_len,)),
    ]
    for ids in sequences:
        full_logits = model.forward_full(ids)
        assert tuple(full_logits.shape) == (len(ids), model.vocab_size)
        cache = model.init_cache()
        check_cache(model, cache, 0)
        max_diff = 0.0
        for pos, token_id in enumerate(ids):
            # 交替覆盖 Python int 和 0 维 LongTensor 两种输入。
            token = token_id.item() if pos % 2 == 0 else token_id
            logits, cache = model.decode_step(token, pos, cache)
            check_cache(model, cache, pos + 1)
            # 逐位置核对也能发现全量路径是否错误地看到了未来位置。
            diff = check_logits(full_logits[pos], logits, f"T={len(ids)}, pos={pos}")
            max_diff = max(max_diff, diff)
        print(f"PASS T={len(ids)}: 所有位置 max abs diff={max_diff:.8g}")


def check_greedy_generation(model):
    """两条独立生成路径每步比较分数和 argmax，共生成 20 个 token。"""
    prompt = torch.tensor([5, 12, 3, 8])
    full_ids = prompt.clone()
    incremental_ids = prompt.clone()
    cache = model.init_cache()
    for pos, token_id in enumerate(prompt):
        step_logits, cache = model.decode_step(token_id, pos, cache)

    generated = []
    max_diff = 0.0
    for step in range(20):
        full_logits = model.forward_full(full_ids)[-1]
        diff = check_logits(full_logits, step_logits, f"generation step={step}")
        max_diff = max(max_diff, diff)
        full_token = full_logits.argmax()
        step_token = step_logits.argmax()
        assert full_token.item() == step_token.item(), f"generation step={step}"
        generated.append(step_token.item())
        full_ids = torch.cat([full_ids, full_token.reshape(1)])
        incremental_ids = torch.cat([incremental_ids, step_token.reshape(1)])
        if step < 19:
            pos = len(incremental_ids) - 1
            step_logits, cache = model.decode_step(step_token, pos, cache)
            check_cache(model, cache, pos + 1)

    assert torch.equal(full_ids, incremental_ids)
    print(f"PASS 贪心生成 20 token: max abs diff={max_diff:.8g}")
    print("生成的 token ID:", generated)


def main():
    torch.manual_seed(7)
    model = TinyDecoder().cpu().eval()
    with torch.inference_mode():
        check_full_vs_incremental(model)
        check_greedy_generation(model)
    print("全部一致性检查通过。")


if __name__ == "__main__":
    main()
