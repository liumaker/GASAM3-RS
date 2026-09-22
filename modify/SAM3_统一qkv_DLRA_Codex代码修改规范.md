# SAM3：统一 qkv 的 DLRA 代码修改规范

## 0. 文档用途

本文档用于直接交给 Codex，让 Codex 在当前 SAM3 仓库中完成 **DLRA（Detail-enhanced Low-Rank Adaptation）** 的代码修改。

目标仓库：

```text
D:\SAM\sam3-main\sam3-main
```

本次只实现 **DLRA**，不要修改 GMF、G-MoE、Prompt、Decoder、Track 等其他模块。

---

# 1. 本次修改的最终目标

在 SAM3 的 **Image Encoder** 中，对全部 32 个 Transformer Blocks 的 Attention 中的统一 `qkv` 投影层加入 DLRA。

SAM3 当前结构已经确认：

```text
Image Encoder = ViT
depth = 32
embed_dim = 1024
num_heads = 16
```

每个 Transformer Block：

```text
Block
├── norm1
├── Attention
│   ├── qkv
│   ├── RoPE(Q,K)
│   ├── Attention(Q,K,V)
│   └── proj
├── residual
├── norm2
└── MLP
```

本项目明确采用：

> **统一 qkv + 一个 DLRA**

而不是把 Q、K、V 拆成三个独立投影层。

---

# 2. SAM3 当前实际代码结构

## 2.1 Image Encoder

文件：

```text
sam3/model/vitdet.py
```

类：

```python
class ViT(nn.Module)
```

SAM3 工厂创建 ViT 的位置：

```text
sam3/model_builder.py
_create_vit_backbone
```

当前实际配置：

```text
depth = 32
embed_dim = 1024
num_heads = 16
use_rope = True
```

---

# 3. Transformer Blocks

文件：

```text
sam3/model/vitdet.py
```

类：

```python
class Block(nn.Module)
```

当前：

```python
self.blocks = nn.ModuleList(...)
```

共：

```text
32 个 Block
```

对应：

```text
index 0  → Block 1
index 1  → Block 2
...
index 31 → Block 32
```

不要因为 `ViT.__init__` 的默认 `depth=12` 而错误地认为 SAM3 只有 12 个 Block。

SAM3 工厂实际传入：

```text
depth = 32
```

---

# 4. Attention 的当前实现

文件：

```text
sam3/model/vitdet.py
```

类：

```python
class Attention(nn.Module)
```

当前统一 Q/K/V 投影：

```python
self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
```

SAM3 的实际数据流：

```text
X
│
▼
self.qkv(X)
│
▼
3072维
│
├── 1024 → Q
├── 1024 → K
└── 1024 → V
```

当前代码逻辑类似：

```python
qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, -1)
q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
```

随后：

```text
Q,K
 ↓
RoPE
 ↓
Attention(Q,K,V)
```

---

# 5. 本次明确采用“统一 qkv DLRA”

SAM3 当前是：

```text
X
 ↓
qkv Linear
 ↓
Q,K,V
```

不是：

```text
X → q_proj → Q
X → k_proj → K
X → v_proj → V
```

本次不要把 SAM3 的 `qkv` 拆成：

```python
q_proj
k_proj
v_proj
```

也不要修改 SAM3 原有的 Q/K/V 拆分方式。

---

# 6. DLRA 的目标形式

DLRA 使用：

\[
Y = W_0X + BAX + C(X)
\]

其中：

- \(W_0X\)：原始冻结 Linear
- \(BAX\)：LoRA 低秩更新
- \(C(X)\)：Detail Conv 分支

对于 SAM3：

\[
W_0 = W_{qkv}
\]

所以：

\[
Y = W_{qkv}X + BAX + C(X)
\]

然后按照 SAM3 原来的代码：

```text
Y
↓
Q,K,V
```

---

# 7. DLRA 的结构

目标数据流：

```text
                    ┌───────────────┐
                    │ frozen qkv   │
                    │ W0 X         │
                    └───────┬───────┘
                            │
X ──────────────────────────┼──────────────┐
                            │              │
                            │          Detail Conv
                            │              │
                            │              ▼
                            │             C(X)
                            │              │
                            ▼              │
                         相加 ◄────────────┘
                            ▲
                            │
                         B(A(X))
                            │
                            │
                          LoRA

                            ↓
                           Y
                            ↓
                      split → Q,K,V
```

也就是说：

> **DLRA 发生在统一 `qkv` Linear 的输出上，然后才拆 Q/K/V。**

---

# 8. LoRA 部分

对原始 `qkv`：

```text
W0 = qkv.weight
```

增加低秩更新：

\[
\Delta W = BA
\]

因此：

\[
Y_{LoRA}=W_0X+BAX
\]

其中：

- `A`：降维
- `B`：升维
- `rank = r`

将 `rank` 做成可配置参数，不要散落在代码中。

如果当前项目已有 LoRA rank 配置或相关配置方式，应优先遵循仓库已有代码风格。

---

# 9. Detail Conv 部分

参考 DLRA 的 Detail Conv：

\[
C(x)=f_\delta
\left(
f_\sigma^9
\left(
x+f_\delta(f_\sigma^3(x))
\right)
\right)
\]

其中：

```text
f_sigma^3 = 3×3 Conv
f_sigma^9 = 9×9 Conv
f_delta = ReLU + BatchNorm
```

数据流：

```text
X
│
▼
3×3 Conv
│
▼
ReLU + BN
│
▼
与原始 X 相加
│
▼
9×9 Conv
│
▼
ReLU + BN
│
▼
C(X)
```

不要自行改成只有 3×3 Conv，也不要擅自删除 9×9 Conv。

---

# 10. Detail Conv 与 qkv 维度

SAM3 的 qkv 输入是 Transformer token：

```text
[B, L, 1024]
```

卷积通常需要：

```text
[B, C, H, W]
```

因此 Codex 必须先检查当前 `Attention.forward()` 中 `x` 的真实 shape，以及是否能可靠获得当前窗口的 H/W。

**不要猜测 H/W。**

重要：

> qkv 的输出是 `3C=3072`，而 Detail Conv 的参考公式作用于 qkv 输入 \(X\)，因此不要直接把 `[B,L,3072]` 当成 `[B,3072,H,W]` 输入 Detail Conv。

优先实现：

```text
X
├── Wqkv X
├── LoRA(X)
└── DetailConv(X)
        ↓
      相加
        ↓
       Y
        ↓
    split Q/K/V
```

如果当前 Attention 的 window/global 数据布局使 Detail Conv 无法直接从 `X` 恢复空间尺寸，必须先检查现有 `window_partition` / `window_unpartition` 以及调用关系，再采用最小改动的可靠转换。

**不能凭猜测硬编码空间尺寸。**

---

# 11. 不要拆分 Q/K/V

禁止把：

```python
self.qkv
```

改造成：

```python
self.q_proj
self.k_proj
self.v_proj
```

禁止实现：

```text
Q → DLRA_Q
K → DLRA_K
V → DLRA_V
```

本次设计明确为：

```text
X
 ↓
统一 DLRA-qkv
 ↓
Y
 ↓
Q,K,V
```

---

# 12. 32 个 Block 全部使用 DLRA

不要只修改 global attention Block。

SAM3 当前 global attention 对应：

```text
Block 8
Block 16
Block 24
Block 32
```

但本次 DLRA 要挂在：

```text
Block 1
Block 2
...
Block 32
```

全部 32 个 Transformer Blocks 的 Attention 上。

因为 global/window attention 最终都使用 Attention 类，所以优先修改 `Attention` 本身，而不是分别修改两套逻辑。

---

# 13. 建议的代码组织

先检查仓库是否已有 LoRA / Adapter 实现。

如果没有合适实现，优先考虑新增：

```text
sam3/model/dlra.py
```

例如：

```python
class DLRALinear(nn.Module):
    ...
```

然后：

```text
Attention
    ↓
DLRALinear
    ↓
qkv output
```

如果仓库已有适合复用的模块，则优先复用，不要重复实现。

---

# 14. DLRALinear 接口要求

应与原：

```python
nn.Linear(1024, 3072)
```

兼容。

目标：

```text
input:
[B,L,1024]

output:
[B,L,3072]
```

推荐接口包含：

```text
in_features
out_features
rank
dropout
detail_conv_enabled
```

但具体命名应遵循当前仓库风格。

---

# 15. 冻结原则

默认：

```text
SAM3 原始 qkv.weight:
冻结

SAM3 原始 qkv.bias:
按原模型策略处理；不要无故改变其训练状态

LoRA A:
训练

LoRA B:
训练

Detail Conv:
训练
```

不要为了方便把原始 qkv 权重全部设成可训练。

如果当前训练脚本已经存在参数冻结机制，应与其兼容。

---

# 16. 初始化

LoRA 应采用低扰动初始化，使初始：

\[
BA \approx 0
\]

即：

```text
LoRA 初始增量 ≈ 0
```

Detail Conv 也不应在加载预训练 SAM3 后突然产生很大的初始扰动。

优先遵循 DLRA 原论文和仓库已有初始化方式，不自行设计复杂策略。

---

# 17. 保持 SAM3 原始 Attention 流程

修改前：

```text
X
 ↓
qkv
 ↓
Q,K,V
 ↓
RoPE(Q,K)
 ↓
scaled_dot_product_attention / flash attention
 ↓
proj
```

修改后：

```text
X
 ↓
DLRA-qkv
 ↓
Q,K,V
 ↓
RoPE(Q,K)
 ↓
scaled_dot_product_attention / flash attention
 ↓
proj
```

不要修改：

```text
RoPE
attention score
scaled_dot_product_attention
flash attention
V
output projection
```

除非为了兼容 DLRA 的输入输出 shape 必须做最小改动。

---

# 18. Window / Global Attention

SAM3 同时存在：

```text
Window Attention
Global Attention
```

两者共享 `Attention` 实现，因此只修改 `Attention` 类即可覆盖全部 32 个 Block。

特别注意：

```text
window partition
window unpartition
```

不能因为加入 Detail Conv 而破坏。

---

# 19. 预训练权重兼容

原始 SAM3 checkpoint 中可能存在：

```text
xxx.attn.qkv.weight
xxx.attn.qkv.bias
```

修改后如果变成：

```text
xxx.attn.qkv.base.weight
```

等新 key，需要处理 state_dict 映射。

要求：

> 原始 SAM3 的 qkv 权重必须能够正确加载到新的 DLRA 模块中的 frozen base Linear。

不要因为新增 DLRALinear 导致整个预训练 checkpoint 无法加载。

如果必须增加 state_dict key 转换，做最小范围的兼容处理。

---

# 20. 参数统计

实现后必须检查：

```text
SAM3 总参数量
SAM3 可训练参数量
DLRA 新增参数量
```

确认：

```text
base qkv.weight
```

仍然冻结。

确认：

```text
LoRA A
LoRA B
Detail Conv
```

可训练。

---

# 21. 必须做的 shape 测试

至少验证：

```text
输入:
[B,L,1024]

DLRA-qkv 输出:
[B,L,3072]
```

然后确认原 Attention 的：

```text
Q
K
V
```

仍然是：

```text
[B,16,L,64]
```

因为：

```text
1024 / 16 = 64
```

---

# 22. 必须测试 Window 与 Global

至少测试：

```text
普通 Window Attention Block
```

和：

```text
Global Attention Block
```

确保：

```text
forward 正常
shape 正常
```

---

# 23. 必须测试完整 Image Encoder

最终至少运行一次最小 Image Encoder forward：

```text
输入图像
 ↓
Patch Embed
 ↓
32 Transformer Blocks
 ↓
DLRA-qkv
 ↓
ViT output
```

确保没有：

```text
shape mismatch
qkv dimension mismatch
window/global attention mismatch
```

---

# 24. 修改范围

本次只实现：

```text
SAM3 Image Encoder
    ↓
Transformer Block
    ↓
Attention
    ↓
统一 qkv
    ↓
DLRA
```

不要修改：

```text
GMF
DSM/RGB融合
G-MoE
Router
Expert
Prompt Encoder
Text Prompt
Point Prompt
Box Prompt
Track
Mask Decoder
Neck/FPN
Potsdam
Vaihingen
```

---

# 25. Codex 执行顺序

## Step 1：检查项目规则

先检查：

```text
AGENTS.md
AGENTS.override.md
```

以及相关子目录中的规则。

必须遵守仓库已有开发规范。

## Step 2：确认当前源码

检查：

```text
sam3/model/vitdet.py
sam3/model_builder.py
```

确认：

```text
ViT
Block
Attention
self.qkv
```

的当前实际实现。

本文档提供的是已确认的结构，但以仓库当前代码为最终依据。

## Step 3：搜索已有 LoRA / Adapter

搜索：

```text
LoRA
LORA
adapter
low_rank
rank
```

优先复用已有实现。

## Step 4：实现 DLRALinear

保持：

```text
[B,L,1024]
 →
[B,L,3072]
```

兼容。

## Step 5：替换 Attention.qkv

将：

```python
self.qkv = nn.Linear(...)
```

替换为兼容的：

```text
DLRALinear
```

但保持后续：

```text
reshape
permute
unbind
RoPE
attention
proj
```

逻辑不变。

## Step 6：检查 checkpoint

确保原始 SAM3 checkpoint 可以加载。

## Step 7：运行最小测试

至少：

```text
DLRALinear forward
Attention forward
Window Attention
Global Attention
完整 Image Encoder forward
```

---

# 26. 最终目标结构

```text
SAM3
│
└── Image Encoder (ViT)
    │
    ├── Block 1
    │   └── Attention
    │       └── DLRA-qkv
    │
    ├── Block 2
    │   └── Attention
    │       └── DLRA-qkv
    │
    ├── ...
    │
    └── Block 32
        └── Attention
            └── DLRA-qkv
```

最终：

```text
             ┌→ Q
X → DLRA-qkv ├→ K
             └→ V
```

而不是：

```text
Q → DLRA
K → DLRA
V → DLRA
```

---

# 27. 最终执行要求

请基于本文档修改当前仓库。

要求：

1. 先检查并遵守 AGENTS.md。
2. 先检查当前真实源码，不要猜测。
3. 检查是否已有 LoRA / Adapter。
4. 实现统一 qkv 的 DLRA。
5. 不拆分 Q/K/V。
6. 覆盖全部 32 个 Image Encoder Transformer Blocks。
7. Window / Global Attention 都必须正常。
8. 不修改原始 Attention 计算逻辑。
9. 原始 qkv 权重保持冻结。
10. LoRA 与 Detail Conv 可训练。
11. 保证原始 SAM3 checkpoint 尽可能直接加载；必要时做最小 state_dict 映射。
12. 增加必要的最小测试。
13. 修改后运行相关测试或最小 forward。
14. 最后报告：
    - 修改文件
    - 每个文件修改内容
    - DLRA 实际数据流
    - 参数量变化
    - checkpoint 加载结果
    - 测试结果
    - 尚未解决的问题

**不要修改 GMF、G-MoE 或其他创新点。**
