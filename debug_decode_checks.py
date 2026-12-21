"""临时诊断 TinyDecoder 全量与增量调用的最小探针。

运行：python debug_decode_checks.py

脚本会显示调用结果或捕获到的异常，方便逐项观察当前实现。
它不是正式的一致性测试，也不会修改模型参数或项目文件。
"""

import torch

from model import TinyDecoder


def show_attempt(label, call):
    """运行一次探针，并把返回值形状或异常打印出来。"""
    try:
        result = call()
        if isinstance(result, torch.Tensor):
            print(f"{label}: Tensor shape={tuple(result.shape)}")
        else:
            print(f"{label}: {result}")
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {exc}")


def main():
    model = TinyDecoder().eval()
    ids = torch.tensor([5, 12, 3, 8], dtype=torch.long)

    with torch.inference_mode():
        show_attempt(
            "full path",
            lambda: model.forward_full(ids),
        )

        show_attempt(
            "decode with Python int token_id and pos",
            lambda: model.decode_step(5, 0, model.init_cache()),
        )

        show_attempt(
            "decode with scalar Tensor token_id and Python int pos",
            lambda: model.decode_step(
                torch.tensor(5, dtype=torch.long),
                0,
                model.init_cache(),
            ),
        )


if __name__ == "__main__":
    main()
