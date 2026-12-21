# Minimal Decoder 踩坑记录

记录本次检查 `model.py` 时发现的问题，方便修完后逐项验证。

## 先跑通全量路径

1. **`TinyDecoder.__init__` 忘了调用 `super().__init__()`。** 创建第一个 `nn.Embedding` 时实测报错：`cannot assign module before Module.__init__() call`。先初始化父类，再给 `self` 挂上 embedding、Block 等子模块。
2. **在 `forward_full` 里创建了两个 Block。** 每次前向都会重新随机初始化权重，而且这两个 Block 不属于模型注册的子模块，增量路径也拿不到它们。应在 `__init__` 里用 `nn.ModuleList` 保存 `n_layer` 个独立的 Block，全量和增量都用这同一组。可以用 `[5, 12, 3, 8]` 验证输出是 `[4, 128]`，并确认同一个模型对同一个输入重复运行时结果一致。

## 再修增量路径

3. **历史 V 取错了。** 拼接 K 时用 `cache[0]`，拼接 V 时要用 `cache[1]`。第一次 cache 是空的，这个错误可能看不出来；从第二步开始，历史 K 就会被误当成历史 V。
4. **单步注意力用了全量的方形 mask。** 一个 head 在单步只有一行 query，分数是 `[1, T_cached + 1]`；方形 mask 会把它广播成多行。实测 Block 在 `pos=0` 时输出 `[1, 64]`，在 `pos=1` 时输出 `[2, 64]`。当前 cache 只有历史和当前位置，不需要 causal mask。拼完各个 head 后，去掉长度为 1 的序列维，让单步输出符合 `[64]` 的约定。
5. **`Block.decode_step` 调了两次 attention。** 第一次只取输出，第二次只取新 cache，实际把同一个计算重做了一遍。调用一次，把返回的两个值分别接住即可。

6. **TinyDecoder 的层间调用没有按层传 cache。** 每一层要收到自己的 cache：Block0 使用 `cache[0]`，Block1 使用 `cache[1]`。Block0 返回的 `cache1` 是 Block0 更新后的 cache，不能拿给 Block1；Block1 返回的 `cache2` 与它一起组成 `[cache1, cache2]`。第二层还必须调用 `Block1`，不能再次调用 `Block0`。不要在旧 cache 上追加一个嵌套列表，否则 cache 结构会越来越深。
7. **位置 tensor 错误地从 token ID 创建。** `pos` 应从传入的位置参数转换为 LongTensor。token ID 和位置编号分别查不同的 embedding 表，不能互相替代。

现在 `TinyDecoder.decode_step` 和 `init_cache` 已接通。先让同一个模型处理四个 token，比较全量 `logits[-1]` 和增量最后一步 logits，目标是最大绝对误差 `< 1e-5`。

## 复盘：只取最后一行能省什么？

生成只需要最后一个位置的 logits。先投影得到 `[T, 128]` 再取 `logits[-1]`，不会省掉前面各行的计算，切片也可能和原张量共享存储。如果要省输出层的计算和内存，可以先从最后的隐藏状态 `[T, 64]` 取最后一行，再投影成 `[128]`。练习阶段先保留 `forward_full` 的 `[T, 128]` 输出，方便逐位置检查。
