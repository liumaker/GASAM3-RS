# GASAM3-RS 三项创新点实现与验收计划

本文档以论文方法为实现依据。RDFF、DELRA、G-MoSE 均作为资料与验收规范；实际执行以用户当前任务为准。

## 1. 整体结构

    RGB + DSM
      ↓
    RDFF：双模态特征金字塔，1/4、1/8、1/16、1/32 融合与通道/空间注意力
      ↓
    SAM3 Image Encoder：冻结的 32 个 ViT blocks
      ├─ 每层 Attention：冻结的 qkv 基础投影
      ├─ DELRA：Q/V 为 LoRA + Detail Conv；K 为 Detail Conv
      └─ 每个 MLP 后各有一个 G-MoSE：4 个专家，Top-3 稀疏路由
      ↓
    SAM3 特征处理与分割头

## 2. 模块实现

### RDFF

两路分别产生四尺度特征，每尺度融合并执行通道/空间联合注意力及残差细化。四尺度拼接后通过 SAM3 兼容投影输出 3 通道输入。兼容投影零初始化，保持预训练 SAM3 的初始行为。

### DELRA

保留原 fused qkv 权重键；基础 Q/K/V 冻结。LoRA 只用于 Q、V，Detail Conv 用于 Q、K、V。更新分别在投影输出拆分后相加，dropout 作用于适配更新。

### G-MoSE

每个 Transformer block 的 MLP 后独立接入 G-MoSE。路由使用全局均值、空间方差和高频能量比；4 专家 Top-3 Softmax。专家由 HFE 与并行 3×3、5×5、7×7 感受野组成，输出经残差加入该层特征。

## 3. 训练与数据协议

- Potsdam：论文指定的 14 个测试 tiles，2_10 验证，7_10 排除，其余训练。
- Vaihingen：30 验证；测试 IDs 为 2,4,6,8,10,12,14,16,20,22,24,27,29,31,33,35,38；其余训练。
- 数据 patch 与论文训练输入均为 1024×1024；仅软件 smoke test 可用 `--resize 224` 等非论文尺寸。
- 训练 100 epochs，batch size 2，AdamW，初始学习率 0.0006，weight decay 0.01，warm-up 后 cosine decay。论文未给出 warm-up 轮数，代码当前默认 5 轮。
- 使用随机水平/垂直翻转及旋转；报告 OA、mIoU、mF1。
- SAM3 预训练参数冻结，RDFF、DELRA、G-MoSE 和任务分割头可训练。

## 4. 验收要求

- 单元测试覆盖 RDFF 四尺度与输入兼容、DELRA 的 Q/K/V 分支、逐层 G-MoSE Top-3、训练冻结策略。
- 运行训练脚本默认配置时三个创新模块均启用。
- 原始 SAM3 checkpoint 的基础参数键和形状保持兼容；新增模块的缺失键必须可识别。
- 记录完整模型构造与一次小尺寸端到端前向结果。
