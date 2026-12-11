# SAM3 DELRA 代码规范（论文结构）

> 文件名保留旧版“统一 qkv DLRA”命名以兼容现有链接；本文内容已按 GASAM3-RS 论文修订。

## 1. 论文结构

在 SAM3 Image Encoder 的每个 Transformer block 中，保留预训练的 fused qkv Linear 及其 checkpoint 键，再把基础结果拆为 Q、K、V，并分别添加 DELRA：

- Q：冻结的预训练投影 + LoRA + Detail Conv。
- K：冻结的预训练投影 + Detail Conv。
- V：冻结的预训练投影 + LoRA + Detail Conv。
- 对三个新增更新分支分别在相加后应用 dropout。

令 X 为 block 输入，DELRA 更新为：

    Q = XWq + Dropout(X Aq Bq + WC,q)
    K = XWk + Dropout(WC,k)
    V = XWv + Dropout(X Av Bv + WC,v)

预训练 Wq/Wk/Wv 冻结。LoRA 的 A 使用 Kaiming 初始化，B 初始化为零。默认 rank 为 8；论文未规定 dropout 概率，当前实现默认 0.1，并可通过构造参数调整。

## 2. Detail Conv

每个 Q/K/V 分支分别计算：

    C(x) = fδ(f9×9(x + fδ(f3×3(x))))

其中 fδ 由归一化和激活组成。实现使用 depthwise spatial convolution 加 pointwise channel mixing，避免在 SAM3 的 1024 维特征上使用不可承受的稠密 9×9 卷积。Detail Conv 输出零初始化，保证加载预训练权重时起始更新为零。

## 3. 集成要求

- 全部 32 个 SAM3 Image Encoder blocks 都启用 DELRA。
- Q/K/V 在原始 fused qkv 投影后拆分，保留 RoPE、attention 和 output projection 的既有数据流。
- attn.qkv.weight 与 attn.qkv.bias 保持原始键名并冻结；新增 DELRA 参数使用独立稳定的 state-dict 前缀。
- 冻结预训练 SAM3 权重时，DELRA 的 LoRA 与 Detail Conv 参数必须保持可训练。
- 不得把 LoRA 添加到 K，也不得把 Q/K/V 的适配更新合并为一个共享低秩分支。
- 原 SAM3 checkpoint 可用 strict=False 加载；只允许新增适配参数缺失，不应屏蔽基础权重的 shape 错误。

## 4. 验收

验证 Q/V 有 LoRA，Q/K/V 都有 Detail Conv；32 个 blocks 均接入；基础 qkv 冻结；新增分支梯度可回传；global/window attention 前向和旧 checkpoint 加载正常。
