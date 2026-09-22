# SAM3 G-MoE 创新点代码修改规范

## 1. 文档用途

本文件是给 Codex 执行的第三阶段代码修改规范。前置阶段应已经完成 GMF 和 DLRA；本阶段只在 SAM3 Image Encoder 后加入一个 G-MoE 模块，不重写前两个阶段。

目标数据流为：

```text
RGB + DSM
   ↓
  GMF
   ↓
SAM3 Image Encoder（32 个 ViT Block，已完成统一 qkv-DLRA）
   ↓
单个 G-MoE
   ↓
后续 SAM3 分割模块
```

## 2. 已确认的 G-MoE 结构

- G-MoE 的位置是 Image Encoder 之后、后续分割模块之前。
- 只添加一个 MoE，不在 32 个 ViT Block 内逐层添加 MoE。
- 用户不使用 `U_0` uncertainty map；不得新增、恢复或依赖 `U_0`。
- 专家为三个分支：`Small`、`Medium`、`Large`。
- 每个专家的通道瓶颈和恢复为：
  - Small：`C → C/8 → C`
  - Medium：`C → C/4 → C`
  - Large：`C → C/2 → C`
- 三个专家分别使用 dilation `1/2/3`。
- 专家融合后的残差输出必须为：`F_out = F + F_MoE`。
- `F` 是 Image Encoder 输出特征；必须确认其真实布局和通道数后再实现。

## 3. Router 输入与论文取层核对要求

Router 的概念输入由以下四类特征组成：

```text
F_high、F_low、Variance、Frequency
```

这里的四类输入是已确认的功能概念，不等于已经确认了当前 SAM3 中的具体 block 编号或张量来源。Codex 必须先核对参考论文实际 backbone 深度、F_low/F_high 的取层定义、Variance/Frequency 的计算方式和下采样/对齐规则，再把它们映射到当前 SAM3。

当前已知 SAM3 Image Encoder 为 32 个 ViT Block：

- Block 1、16、24、32 使用 global attention。
- 其余 Block 使用 window attention。

不得把参考论文中可能出现的 Block 11、21、32 直接当成最终取层方案。Block 11/21/32 只有在核对参考论文并与当前 SAM3 结构完成映射后才能使用；如果论文 backbone 深度或编号体系不同，必须记录映射理由，或提出需要确认的问题。

核对结果必须写入代码注释或阶段报告，至少包括：论文 backbone 深度、论文层编号、当前 SAM3 对应层、张量 shape、是否需要投影/插值/池化。没有核对结果时，不得硬编码未经证实的取层编号。

## 4. 实现边界

### 允许修改

- 新增独立的 G-MoE、Router 和三个专家模块。
- 在 Image Encoder 输出到后续分割模块之间插入一次 G-MoE。
- 为 Router 所需的已核实中间特征增加最小、可追溯的特征导出接口。
- 增加配置项、state-dict 前缀、shape 检查和测试。

### 禁止修改

- 禁止删除、替换或绕过 GMF。
- 禁止修改已完成的 unified qkv-DLRA 结构；尤其不能把一个 qkv Linear 拆回 q/k/v 三个 Linear。
- 禁止修改 32 个 Block 的数量及 global/window attention 分配。
- 禁止在每个 Block 内重复插入 MoE，除非另有明确任务。
- 禁止使用 `U_0` uncertainty map。
- 禁止把未经核实的 Block 11/21/32 作为硬编码最终方案。
- 禁止修改 decoder、mask head 或 loss 来替代 G-MoE 的插入。

## 5. 张量与专家实现契约

### Image Encoder 输出

Codex 必须先确认 Image Encoder 输出是 `[B,C,H,W]`、`[B,L,C]` 还是包含多尺度/字典的结构。G-MoE 内部可以使用最适合卷积专家的布局，但进入和离开模块时必须显式转换，并验证 `B、C、H、W/L` 一致。

### 专家

每个专家都必须保持输入输出通道为 `C`，中间通道按比例取整且至少为 1：

```text
Small  : C → max(1, floor(C/8)) → C，dilation=1
Medium : C → max(1, floor(C/4)) → C，dilation=2
Large  : C → max(1, floor(C/2)) → C，dilation=3
```

具体卷积核、归一化和激活函数应优先沿用当前 SAM3/仓库已有约定；不得借 G-MoE 名义引入未确认的额外创新。

### Router 与融合

- Router 必须接收四类已核实并完成空间/通道对齐的特征：F_high、F_low、Variance、Frequency。
- Router 输出三个专家的路由权重；权重归一化方式必须在代码中明确，不能产生 shape 不确定或未归一化的隐式广播。
- 加权专家结果得到 `F_MoE`，最终严格计算 `F_out = F + F_MoE`。
- 残差分支必须保证 dtype、device、空间尺寸和通道数一致。

## 6. 推荐实施顺序

1. 读取前两阶段交接记录，建立包含 GMF 和 unified qkv-DLRA 的基线。
2. 核对参考论文的 backbone 深度、F_low/F_high 取层和 Variance/Frequency 定义，并与当前 32 Block SAM3 映射。
3. 读取 Image Encoder 输出契约，确定唯一的 G-MoE 插入位置。
4. 先实现三个可独立测试的专家，再实现 Router 和加权融合。
5. 插入单个 G-MoE，保持前后接口和残差输出稳定。
6. 运行验证，检查旧 checkpoint、梯度、shape 和前两阶段结构完整性。

## 7. 阶段验证要求

- 三个专家单独 forward，确认输出通道均为 `C`，dilation 分别为 1、2、3。
- Router 四类输入均存在且 shape 对齐；缺失任何一类时应明确报错，而不是用 `U_0` 或零张量静默替代。
- G-MoE forward 满足 `F_out = F + F_MoE`，并可反向传播。
- 验证 batch size、不同空间尺寸和实际 SAM3 输出布局。
- 确认 G-MoE 只被调用一次，位置确实在 Image Encoder 后。
- 确认 GMF 仍在 Image Encoder 之前，unified qkv-DLRA 仍覆盖全部 32 个 Block。
- 运行 checkpoint 加载和最小端到端 forward；记录新增键、missing/unexpected keys 和测试结果。

## 8. 完成后的交接记录

必须记录：实际插入文件/类/调用位置、论文取层核对结论、四类 Router 特征的实际来源和 shape、三个专家配置、测试命令与结果、任何未决假设。若论文核对不能完成，应停止在取层映射处并报告，不得以未经证实的 block 编号完成实现。
