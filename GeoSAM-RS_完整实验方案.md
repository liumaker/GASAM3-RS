# GeoSAM-RS 完整实验方案

## 1. 实验目标

本文以 SAM3 为基础模型，面向 Potsdam 和 Vaihingen 遥感语义分割任务，在冻结 SAM3 原始主体参数的基础上，引入三个互补模块：

1. **DAFF / GMF：多模态特征融合模块**
   - 放置于 SAM3 Image Encoder 之前。
   - 融合 RGB 与 DSM。
   - 解决单一 RGB 模态信息不足的问题。

2. **DLRA：多尺度低秩适配模块**
   - 放置于 SAM3 Image Encoder 内部。
   - 在 LoRA 的基础上引入不同尺度的卷积建模。
   - 解决遥感图像中目标尺度差异较大的问题。
   - 不以边界增强作为主要创新解释，因此不专门设置 Boundary F1 / Boundary IoU。

3. **G-MoE：几何/层级感知混合专家模块**
   - 放置于 SAM3 Image Encoder 之后。
   - 当前实现位于 neck 的 scale=1.0 特征 refinement 位置。
   - Router 使用 ViT Block 11 和 Block 32 的特征作为低层/高层信息。
   - 不使用 variance、frequency 或 U0。
   - 通过不同容量和不同感受野的 Expert 进行自适应特征建模。

实验目标是分别验证三个模块的有效性，并通过组合实验验证三者之间的互补性。

---

# 2. 数据集

## 2.1 Potsdam

采用 Potsdam 遥感语义分割数据集。

类别共 6 类：

1. Impervious Surface
2. Building
3. Low Vegetation
4. Tree
5. Car
6. Clutter

## 2.2 Vaihingen

采用 Vaihingen 遥感语义分割数据集。

同样使用上述 6 类。

## 2.3 数据划分

采用固定的 tile-level 数据划分：

| Dataset | Train | Val | Test |
|---|---:|---:|---:|
| Potsdam | 936 | 144 | 288 |
| Vaihingen | 147 | 18 | 45 |
| **Total** | **1083** | **162** | **333** |

所有实验使用完全相同的数据划分。

---

# 3. 输入数据

## 3.1 RGB

输入 RGB 三通道遥感影像。

## 3.2 DSM

使用 DSM 作为辅助高程信息，输入为单通道。

## 3.3 RGB + DSM

完整模型采用：

```text
RGB [3 channels]
       +
DSM [1 channel]
       ↓
DAFF / GMF
       ↓
SAM3 Image Encoder
```

输入尺寸统一为：

```text
1008 × 1008
```

Ignore Label：

```text
255
```

---

# 4. 总体模型结构

完整模型的数据流：

```text
                RGB
                 │
                 │
                DSM
                 │
                 ▼
        ┌─────────────────┐
        │   DAFF / GMF    │
        │ Multimodal Fuse │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │ SAM3 Image      │
        │ Encoder (ViT)   │
        │                 │
        │ + DLRA          │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │     G-MoE       │
        │                 │
        │ Router:         │
        │ Block 11 + 32   │
        │                 │
        │ Expert 1        │
        │ Expert 2        │
        │ Expert 3        │
        └────────┬────────┘
                 │
                 ▼
       Semantic Segmentation Head
                 │
                 ▼
            Segmentation
```

模块位置：

- DAFF/GMF：Image Encoder **之前**
- DLRA：Image Encoder **内部**
- G-MoE：Image Encoder **之后**
- G-MoE 当前属于 post-encoder / neck feature refinement

本文任务为 AIRS 六类语义分割，不以 SAM3 原始 prompt segmentation 作为主要实验任务。

---

# 5. 统一训练设置

| 设置 | 参数 |
|---|---|
| Optimizer | AdamW |
| Batch Size | 1 |
| Initial LR | 1e-4 |
| Weight Decay | 1e-4 |
| Epoch | 20 |
| Loss | CE + Dice |
| Input Size | 1008 × 1008 |
| Ignore Label | 255 |
| Data Augmentation | Horizontal Flip + Vertical Flip |
| Checkpoint | Best Validation Checkpoint |
| SAM3 原始参数 | Frozen |
| 新增模块 | Trainable |
| Segmentation Head | Trainable |

所有实验采用统一训练策略。

---

# 6. 参数冻结策略

```text
SAM3 Original Parameters
        ↓
      Frozen

DAFF / GMF
        ↓
     Trainable

DLRA
        ↓
     Trainable

G-MoE
        ↓
     Trainable

Semantic Segmentation Head
        ↓
     Trainable
```

所有实验保持相同冻结策略。

---

# 7. 随机种子策略

## 7.1 主实验

以下实验采用 3 个随机种子：

```text
2026
2027
2028
```

包括：

- B0
- B1
- Ours

最终报告：

```text
Mean ± Std
```

## 7.2 消融实验

其他消融实验默认使用：

```text
Seed = 2026
```

如果关键消融结果差异较小或结论不稳定，再增加重复实验。

---

# 8. 实验一：整体主实验

## 8.1 实验目的

验证：

1. DAFF/GMF 是否有效；
2. DLRA 是否有效；
3. G-MoE 是否有效；
4. 三个模块是否具有互补性；
5. 完整模型是否获得整体性能提升。

## 8.2 主实验矩阵

| 实验 | RGB | GMF | DLRA | G-MoE |
|---|---:|---:|---:|---:|
| **B0** | ✓ | ✗ | ✗ | ✗ |
| **B1** | ✓ | ✓ | ✗ | ✗ |
| **B2** | ✓ | ✗ | ✓ | ✗ |
| **B3** | ✓ | ✗ | ✗ | ✓ |
| **B4** | ✓ | ✓ | ✓ | ✗ |
| **B5** | ✓ | ✓ | ✗ | ✓ |
| **B6** | ✓ | ✗ | ✓ | ✓ |
| **Ours** | ✓ | ✓ | ✓ | ✓ |

## 8.3 实验逻辑

### B0 → B1

验证 RGB + DSM 多模态融合是否有效。

### B0 → B2

验证 DLRA 是否能够提升 SAM3 对遥感图像多尺度特征的建模能力。

### B0 → B3

验证 G-MoE 是否能够通过层级特征引导专家路由提升分割性能。

### B4 / B5 / B6

验证三个模块之间是否存在功能互补，而不是重复建模同一种信息。

### Ours

验证 DAFF + DLRA + G-MoE 联合后的整体效果。

---

# 9. 实验二：DAFF / GMF 消融实验

## 9.1 实验目的

验证 RGB 与 DSM 的互补性，以及 GMF/DAFF 的融合机制。

## 9.2 模态消融

| 实验 | RGB | DSM | 融合方式 |
|---|---:|---:|---|
| D1 | ✓ | ✗ | — |
| D2 | ✗ | ✓ | — |
| D3 | ✓ | ✓ | Concatenation |
| D4 | ✓ | ✓ | Element-wise Addition |
| **D5** | ✓ | ✓ | **GMF / DAFF** |

## 9.3 主要比较指标

- mIoU
- OA
- Macro-F1
- Per-class IoU

重点观察：

- Impervious Surface
- Building
- Low Vegetation
- Tree
- Car
- Clutter

## 9.4 实验结论目标

回答：

1. DSM 是否提供了 RGB 中缺失的辅助信息？
2. GMF/DAFF 是否比简单 RGB+DSM 拼接具有更好的融合能力？

---

# 10. 实验三：DLRA 消融实验

## 10.1 DLRA 的实验定位

DLRA 不再以“边界增强”作为主要验证链条，而定位为：

```text
不同尺度卷积
        ↓
不同局部感受野
        ↓
多尺度特征建模
        ↓
适应遥感目标尺度差异
```

因此不设置专门针对 DLRA 的 Boundary F1 / Boundary IoU。

---

# 11. DLRA 基础结构对比

| 实验 | LoRA | 3×3 Conv | 9×9 Conv | DLRA |
|---|---:|---:|---:|---:|
| L1 | ✗ | ✗ | ✗ | ✗ |
| L2 | ✓ | ✗ | ✗ | ✗ |
| L3 | ✗ | ✓ | ✗ | ✗ |
| L4 | ✗ | ✗ | ✓ | ✗ |
| **L5** | ✓ | ✓ | ✓ | ✓ |

## 11.1 L1：原始 SAM3

作为 DLRA 对比基线。

## 11.2 L2：标准 LoRA

验证普通低秩适配带来的性能提升。

## 11.3 L3：LoRA + 3×3

验证较小尺度卷积建模的作用。

## 11.4 L4：LoRA + 9×9

验证较大尺度卷积建模的作用。

## 11.5 L5：完整 DLRA

```text
LoRA
 +
3×3 Conv
 +
9×9 Conv
```

验证多尺度卷积联合建模是否优于单一尺度。

---

# 12. DLRA 多尺度卷积消融

| 实验 | 3×3 | 9×9 |
|---|---:|---:|
| MS1 | ✓ | ✗ |
| MS2 | ✗ | ✓ |
| **MS3** | ✓ | ✓ |

主要指标：

- mIoU
- OA
- Macro-F1
- Per-class IoU

---

# 13. DLRA Rank 消融

如果计算资源允许：

| Rank | mIoU | OA | Macro-F1 | Trainable Params |
|---:|---:|---:|---:|---:|
| r=4 | | | | |
| r=8 | | | | |
| r=16 | | | | |

目的：

> 分析低秩空间大小对模型性能和参数量的影响。

---

# 14. DLRA 多尺度目标分析

不增加新的边界指标，直接通过六类 IoU 分析：

- Impervious Surface
- Building
- Low Vegetation
- Tree
- Car
- Clutter

观察不同类别的性能变化。

重点分析：

> DLRA 是否能够在不同尺度、不同空间结构的目标上带来具有代表性的性能提升。

注意：没有额外统计依据时，不直接将某一类别绝对定义为某一种尺度目标。

---

# 15. 实验四：G-MoE Router 消融

## 15.1 当前 G-MoE Router

当前实现使用：

```text
ViT Block 11 Feature
        +
ViT Block 32 Feature
        ↓
      Router
        ↓
Expert Selection
```

其中：

- Block 11：低层/较早阶段特征
- Block 32：高层/较深阶段特征

当前版本：

```text
不使用 U0
不使用 variance
不使用 frequency
```

---

# 16. Router 输入消融

| 实验 | Block 11 | Block 32 |
|---|---:|---:|
| G1 | ✓ | ✗ |
| G2 | ✗ | ✓ |
| **G3** | ✓ | ✓ |

### G1：Low-level Only

Router 只使用 Block 11。

### G2：High-level Only

Router 只使用 Block 32。

### G3：Low + High

Router 使用 Block 11 + Block 32。

G3 为最终模型采用的 Router 输入方式。

---

# 17. 实验五：Expert 数量消融

| 实验 | Expert 数量 |
|---|---:|
| E1 | 1 |
| E2 | 2 |
| **E3** | 3 |
| E4 | 4 |

目的：

> 分析 G-MoE 中 Expert 数量对性能与计算开销的影响。

同时观察：

- mIoU
- OA
- Macro-F1
- Trainable Parameters
- FLOPs
- GPU Memory
- Latency

---

# 18. 实验六：Expert Capacity 消融

最终 G-MoE 中不同 Expert 具有不同容量。

例如：

```text
Expert 1:
C → C/8 → C

Expert 2:
C → C/4 → C

Expert 3:
C → C/2 → C
```

实验：

| 实验 | Expert Capacity |
|---|---|
| EC1 | 相同 |
| EC2 | 不同 |

目的：

> 验证不同 Expert 容量是否能够提供不同的特征建模能力。

---

# 19. 实验七：Expert Receptive Field 消融

通过不同 dilation 设置不同感受野，例如：

```text
Expert 1: dilation = 1
Expert 2: dilation = 2
Expert 3: dilation = 3
```

实验：

| 实验 | Receptive Field |
|---|---|
| RF1 | 相同 |
| RF2 | 不同 |

目的：

> 验证不同感受野对 G-MoE 特征建模的贡献。

---

# 20. 实验八：Capacity + Receptive Field 联合消融

| 实验 | Capacity | Receptive Field |
|---|---|---|
| M1 | 相同 | 相同 |
| M2 | 不同 | 相同 |
| M3 | 相同 | 不同 |
| **M4** | **不同** | **不同** |

最终模型采用：

```text
不同 Capacity
+
不同 Receptive Field
```

目的：

> 验证 G-MoE 的性能提升是否来自不同 Expert 具有不同的建模能力，而不仅仅是增加多个 Expert。

---

# 21. 实验九：普通 MoE 与 G-MoE 对比

| 方法 | Router 输入 | Expert |
|---|---|---|
| Single Expert | — | 1 |
| Static MoE | 固定 | 多 Expert |
| Dynamic MoE | 单一特征 | 多 Expert |
| **G-MoE** | **Block 11 + Block 32** | **多尺度/不同容量 Expert** |

核心比较：

```text
普通 MoE
      ↓
G-MoE
```

主要指标：

- mIoU
- OA
- Macro-F1
- Per-class IoU

---

# 22. 实验十：模块组合实验

完整矩阵：

| 实验 | GMF | DLRA | G-MoE |
|---|---:|---:|---:|
| B0 | ✗ | ✗ | ✗ |
| B1 | ✓ | ✗ | ✗ |
| B2 | ✗ | ✓ | ✗ |
| B3 | ✗ | ✗ | ✓ |
| B4 | ✓ | ✓ | ✗ |
| B5 | ✓ | ✗ | ✓ |
| B6 | ✗ | ✓ | ✓ |
| Ours | ✓ | ✓ | ✓ |

重点观察：

```text
单模块提升
      ↓
双模块组合
      ↓
三模块组合
```

从而验证三个模块之间的互补关系。

---

# 23. 实验十一：效率实验

比较至少：

- B0
- B1
- Ours

如果计算资源允许，可加入 B2、B3。

## 23.1 参数量

统计：

```text
Total Parameters
Trainable Parameters
Trainable Ratio
```

## 23.2 计算量

统计：

```text
FLOPs
```

## 23.3 推理速度

统一：

```text
GPU
Batch Size = 1
Input = 1008 × 1008
```

统计：

- 单张图推理时间
- FPS / Throughput

## 23.4 显存

统计：

```text
Peak GPU Memory
```

---

# 24. 实验十二：定性可视化

定性实验用于直观观察不同模型的分割结果，不作为主要定量指标。

建议选择具有代表性的 Potsdam 和 Vaihingen 场景。

统一展示：

```text
RGB
DSM
Ground Truth
B0 Prediction
Ours Prediction
Error Map
```

## 24.1 场景选择

尽量包含：

- 大面积建筑区域
- 密集建筑区域
- 汽车密集区域
- Tree / Low Vegetation 混合区域
- Clutter 较多区域
- RGB 与 DSM 差异明显的区域

---

# 25. G-MoE 专门可视化

额外保存：

```text
RGB
DSM
GT
Prediction

Expert 1 Routing Map
Expert 2 Routing Map
Expert 3 Routing Map
```

如果 Router 输出概率，则优先展示：

```text
Expert 1 Probability Map
Expert 2 Probability Map
Expert 3 Probability Map
```

用于观察不同空间区域的 Expert 选择倾向。

---

# 26. 混淆矩阵

分别生成：

- Potsdam B0
- Potsdam Ours
- Vaihingen B0
- Vaihingen Ours

必要时增加：

- B1
- Ours

重点观察类别之间的混淆关系。

---

# 27. 评价指标

## 27.1 mIoU

作为核心指标：

```text
mIoU = mean(IoU_class)
```

## 27.2 OA

整体像素分类准确率。

## 27.3 Macro-F1

六个类别分别计算 F1 后取平均。

## 27.4 Per-class IoU

分别报告：

| Class |
|---|
| Impervious Surface |
| Building |
| Low Vegetation |
| Tree |
| Car |
| Clutter |

不设置专门的 Boundary F1 / Boundary IoU。

---

# 28. 数据集结果报告方式

Potsdam 和 Vaihingen 分别报告。

建议主要表格：

| Method | Potsdam mIoU | Potsdam OA | Potsdam F1 | Vaihingen mIoU | Vaihingen OA | Vaihingen F1 |
|---|---:|---:|---:|---:|---:|---:|

Combined Dataset 结果作为辅助结果，不作为主要结论依据。

---

# 29. 主结果表

论文正文重点展示：

| Method | GMF | DLRA | G-MoE | Potsdam mIoU | Vaihingen mIoU |
|---|---:|---:|---:|---:|---:|
| B0 | ✗ | ✗ | ✗ | | |
| B1 | ✓ | ✗ | ✗ | | |
| B4 | ✓ | ✓ | ✗ | | |
| B5 | ✓ | ✗ | ✓ | | |
| **Ours** | ✓ | ✓ | ✓ | | |

B2/B3/B6 放入完整消融表。

---

# 30. 完整消融表

| Method | GMF | DLRA | G-MoE | mIoU | OA | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | ✗ | ✗ | ✗ | | | |
| B1 | ✓ | ✗ | ✗ | | | |
| B2 | ✗ | ✓ | ✗ | | | |
| B3 | ✗ | ✗ | ✓ | | | |
| B4 | ✓ | ✓ | ✗ | | | |
| B5 | ✓ | ✗ | ✓ | | | |
| B6 | ✗ | ✓ | ✓ | | | |
| Ours | ✓ | ✓ | ✓ | | | |

---

# 31. 实验代码改造要求

## 31.1 train_airs_semantic.py

统一支持：

```text
--variant
--enable_gmf
--enable_gmoe
--dlra_rank
--detail_conv_enabled
--seed
```

能够直接控制：

```text
GMF ON/OFF
DLRA ON/OFF
G-MoE ON/OFF
```

## 31.2 参数记录

每次实验记录：

```text
Total Parameters
Trainable Parameters
Trainable Ratio
```

## 31.3 实验配置记录

每个 checkpoint 保存：

```text
Dataset
Seed
Epoch
Learning Rate
Batch Size
Weight Decay

GMF
DLRA
DLRA Rank
Conv Kernel

G-MoE
Number of Experts
Router Inputs
Expert Capacity
Expert Dilation
```

---

# 32. eval_airs_semantic.py

统一使用：

```text
Best Validation Checkpoint
```

进行测试。

输出：

```text
Potsdam:
    OA
    mIoU
    Macro-F1
    Per-class IoU

Vaihingen:
    OA
    mIoU
    Macro-F1
    Per-class IoU
```

同时生成：

```text
Confusion Matrix
Prediction Mask
Error Map
```

测试集只在最终评估阶段使用。

---

# 33. benchmark_airs.py

统一测试：

```text
Params
Trainable Params
FLOPs
Latency
Throughput
Peak Memory
```

要求：

```text
Same GPU
Same Input Size
Same Batch Size
Same Precision
```

保证效率比较公平。

---

# 34. 实验执行顺序

## Phase 1：代码正确性

```text
1. 数据完整性检查
2. CPU Smoke Test
3. GMF Unit Test
4. DLRA Unit Test
5. G-MoE Unit Test
6. Full Model Forward
7. Checkpoint Loading
```

## Phase 2：基础模型

首先运行：

```text
B0
```

确认 SAM3 + Semantic Head 可以正常训练。

## Phase 3：三个模块单独验证

运行：

```text
B1
B2
B3
```

分别验证：

```text
GMF
DLRA
G-MoE
```

## Phase 4：组合实验

运行：

```text
B4
B5
B6
Ours
```

## Phase 5：深入消融

### GMF

```text
D1-D5
```

### DLRA

```text
L1-L5
MS1-MS3
Rank 4/8/16
```

### G-MoE

```text
G1-G3
E1-E4
EC1-EC2
RF1-RF2
M1-M4
```

## Phase 6：效率

```text
B0
B1
B2
B3
Ours
```

## Phase 7：可视化

```text
Prediction
Error Map
Confusion Matrix
Expert Routing Map
```

---

# 35. 最终论文实验体系

```text
实验体系
│
├── 1. 主实验
│     ├── SAM3 Baseline
│     ├── +GMF
│     ├── +GMF+DLRA
│     ├── +GMF+G-MoE
│     └── Ours
│
├── 2. 整体消融
│     ├── GMF
│     ├── DLRA
│     ├── G-MoE
│     ├── GMF+DLRA
│     ├── GMF+G-MoE
│     ├── DLRA+G-MoE
│     └── Full
│
├── 3. GMF 消融
│     ├── RGB
│     ├── DSM
│     ├── RGB+DSM
│     ├── Simple Fusion
│     └── GMF
│
├── 4. DLRA 消融
│     ├── SAM3
│     ├── LoRA
│     ├── 3×3
│     ├── 9×9
│     ├── 3×3+9×9
│     └── Rank
│
├── 5. G-MoE 消融
│     ├── Router
│     ├── Expert 数量
│     ├── Expert Capacity
│     ├── Receptive Field
│     ├── Capacity + RF
│     └── 普通 MoE vs G-MoE
│
├── 6. 效率实验
│     ├── Params
│     ├── Trainable Params
│     ├── FLOPs
│     ├── Memory
│     └── Latency
│
└── 7. 定性实验
      ├── Prediction
      ├── Error Map
      ├── Confusion Matrix
      └── Expert Routing
```

---

# 36. 三个创新点最终实验逻辑

```text
                    GeoSAM-RS
                        │
           ┌────────────┼────────────┐
           ↓            ↓            ↓
         GMF          DLRA         G-MoE
           │            │            │
           ↓            ↓            ↓
      多模态信息      多尺度特征     层级特征
        融合           适配          自适应建模
           │            │            │
           ↓            ↓            ↓
      RGB + DSM       3×3/9×9      Block11/32
           │            │            │
           └────────────┼────────────┘
                        ↓
                 SAM3 Segmentation
                        ↓
                Potsdam / Vaihingen
```

## 核心评价指标

**mIoU + OA + Macro-F1 + Per-class IoU**

## 三个创新点对应关系

| 创新点 | 核心问题 | 核心方法 | 主要验证 |
|---|---|---|---|
| **GMF / DAFF** | RGB 单模态信息不足 | RGB + DSM 多模态融合 | 模态与融合方式消融 |
| **DLRA** | 遥感目标尺度差异 | 多尺度低秩特征适配 | LoRA、3×3、9×9、多尺度、Rank |
| **G-MoE** | 不同层级特征需要自适应建模 | Block 11 + Block 32 Router + 多 Expert | Router、Expert 数量、Capacity、RF、MoE 对比 |

> **说明：本方案保留定性实验，但已经完全移除“外部方法对比实验”；同时 DLRA 不以边界增强作为主要验证目标，因此不设置 Boundary F1 / Boundary IoU。**
