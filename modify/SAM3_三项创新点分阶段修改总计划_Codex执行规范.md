# SAM3 三项创新点分阶段修改代码总计划

## 1. 目标与执行原则

本文件是给 Codex 的总执行计划。原始 SAM3 代码尚未实现三项创新点，必须按以下顺序分阶段修改：

```text
阶段 1：GMF
    ↓
阶段 2：DLRA
    ↓
阶段 3：G-MoE
```

每个阶段都必须先读取当前代码和上一阶段交接记录，完成本阶段验证后才能进入下一阶段。阶段之间不允许把未确认的参考论文细节当成代码事实。

已有的 DLRA 规范文件为：

`SAM3_统一qkv_DLRA_Codex代码修改规范.md`

它作为阶段 2 的专用规范，与本总计划配合使用。

## 2. 最终确认的整体结构

```text
RGB + DSM
   ↓
GMF
   ↓
SAM3 Image Encoder
   ├─ 32 个 ViT Block
   ├─ Block 1/16/24/32：global attention
   ├─ 其余 Block：window attention
   └─ 阶段 2：每个 Block 的 unified qkv 上挂一个 DLRA
        （一个 qkv Linear + 一个 DLRA，不拆 q/k/v）
   ↓
单个 G-MoE
   ├─ Small：C→C/8→C，dilation=1
   ├─ Medium：C→C/4→C，dilation=2
   ├─ Large：C→C/2→C，dilation=3
   └─ F_out = F + F_MoE
   ↓
后续 SAM3 分割模块
```

G-MoE Router 的概念输入为 `F_high、F_low、Variance、Frequency`，但这些特征的具体取层和计算方式必须先核对参考论文及当前 SAM3 代码。用户不使用 `U_0` uncertainty map。

## 3. 通用工作规约

每个阶段开始时，Codex 必须：

1. 查看工作区状态和当前代码版本。
2. 阅读 SAM3 实际模块、调用链、配置和测试，而不是只按文件名猜测。
3. 阅读本阶段专用规范和前一阶段交接记录。
4. 先建立可运行基线并记录 checkpoint 加载、最小 forward 和关键 shape。
5. 修改前列出预计修改文件；修改后列出实际修改文件。

每个阶段结束时，必须：

- 运行本阶段测试和最小端到端 forward。
- 检查新增参数的 state-dict、旧 checkpoint 行为和 missing/unexpected keys。
- 检查梯度、dtype、device、shape 和异常输入。
- 写交接记录：文件、类/函数、插入点、接口、测试命令、结果、已知限制。
- 将交接记录作为下一阶段的输入，不得只口头说明。

## 4. 阶段 1：GMF

### 目标

实现并接入 `RGB + DSM → GMF → SAM3 Image Encoder`。GMF 必须是 Image Encoder 之前的单独融合模块。

### 开始前必须核对

- SAM3 Image Encoder 的真实构造函数和 `forward`。
- 实际输入/PatchEmbed 接口、通道数、布局、归一化和分辨率。
- 数据 batch 中 RGB/DSM 的字段、shape、dtype、数值范围和对齐情况。

只有完成这些核对后，才能确定具体插入代码位置。不得假设 PatchEmbed 必然接受 4 通道，也不得擅自把 DSM 拼接到 RGB 后修改输入层。

### 允许修改

- GMF 模块、RGB/DSM 数据传递、必要的配置和 Image Encoder 前的调用链。
- 与上述接口直接相关的 shape 检查和测试。

### 禁止修改

- DLRA、G-MoE、Router、decoder、loss 和 32 Block attention 结构。
- 未经确认的 GMF 论文子结构或额外损失。

### 完成标准

合法 RGB/DSM 可以通过 GMF 进入 Image Encoder；错误输入有明确报错；原始 Image Encoder 的 32 Block 及 global/window 分配未改变；交接记录完整。

## 5. 阶段 2：DLRA

### 目标

严格按已有 `SAM3_统一qkv_DLRA_Codex代码修改规范.md` 实现 DLRA：

- SAM3 Image Encoder 共 32 个 ViT Block。
- 全部 32 个 Block 的 Attention 都覆盖 DLRA。
- 每个 Attention 保持一个统一的 `qkv` Linear，并在这个 unified qkv 上挂一个 DLRA。
- 不拆成 q/k/v 三个 Linear。
- 保留原有 `RoPE → Attention → proj` 数据流和 Window/Global Attention 行为。

### 允许修改

- Attention/qkv 相关实现、DLRA 模块、配置、checkpoint 兼容处理和针对性的测试。

### 禁止修改

- GMF 的实现和输入输出契约。
- G-MoE、Router、专家和 decoder。
- Block 数量、global/window attention 分配或其他无关模型结构。

### 完成标准

确认 32 个 Block 均有 DLRA；unified qkv 仍为一个 Linear；Window/Global 两类 attention 均通过测试；旧 checkpoint 加载策略、shape、梯度和参数统计有记录；交接记录完整。

## 6. 阶段 3：G-MoE

### 目标

在已完成 DLRA 的 Image Encoder 之后只加入一个 G-MoE，并将输出传给后续分割模块。

### 固定结构

- 不使用 `U_0` uncertainty map。
- Small：`C→C/8→C`，dilation 1。
- Medium：`C→C/4→C`，dilation 2。
- Large：`C→C/2→C`，dilation 3。
- 残差输出：`F_out = F + F_MoE`。
- Router 概念输入：`F_high、F_low、Variance、Frequency`。

### 取层核对红线

当前 SAM3 已知是 32 个 ViT Block：Block 1、16、24、32 为 global attention，其余为 window attention。参考论文的 F_low/F_high 来源必须先核对论文实际 backbone 深度、层编号和定义，再映射到当前 SAM3。

不得未经核实把 Block 11/21/32 当成最终定案。若论文使用不同深度或编号体系，必须记录映射依据；若无法核对，阶段 3 应停在取层设计并报告，而不是硬编码猜测。

### 允许修改

- 单个 G-MoE、Router、三个专家、已核实特征导出接口、配置和测试。

### 禁止修改

- GMF、unified qkv-DLRA、32 Block 数量及 attention 分配。
- 在每个 ViT Block 中插入 MoE。
- 引入 `U_0` 或用零张量静默替代缺失的 Router 输入。

### 完成标准

三个专家 shape/dilation 正确；四类 Router 输入已核实并对齐；G-MoE 只调用一次且位于 Image Encoder 后；残差公式成立；前两阶段回归测试通过；交接记录完整。

## 7. 后续 Codex 的防破坏规则

后续执行者必须遵守以下规则：

1. 每次修改前先读取已有阶段交接记录和 `git diff`，不得用重构覆盖已完成模块。
2. 后续阶段只能修改本阶段允许范围；需要跨阶段改动时，先说明原因、影响文件和回归测试，再实施。
3. 任何涉及 GMF、DLRA、G-MoE 接口的改动，都必须保留原有测试并增加对应回归测试。
4. 不得通过复制旧代码、改名模块或绕过调用链来“伪造”阶段完成；实际运行路径必须经过 GMF→Image Encoder(+DLRA)→G-MoE。
5. 不得删除旧 checkpoint 兼容逻辑或静默忽略加载错误。
6. 不得把参考论文的未核实层编号、输入定义或 `U_0` 带入最终代码。
7. 最终提交前检查模块顺序、32 Block 结构、unified qkv、专家配置、残差公式和所有阶段测试结果。

## 8. 最终验收清单

- [ ] RGB + DSM 先经过 GMF。
- [ ] SAM3 Image Encoder 仍为 32 个 ViT Block。
- [ ] Block 1/16/24/32 为 global attention，其余为 window attention。
- [ ] 全部 32 个 Attention 使用 unified qkv-DLRA；没有拆成 q/k/v 三个 Linear。
- [ ] Image Encoder 后只有一个 G-MoE。
- [ ] Small/Medium/Large 的通道比例和 dilation 分别为 1/8、1/4、1/2 与 1、2、3。
- [ ] 输出严格为 `F_out = F + F_MoE`。
- [ ] Router 使用 F_high、F_low、Variance、Frequency 的已核实来源。
- [ ] 未使用 `U_0`，未未经核实硬编码 Block 11/21/32。
- [ ] 阶段测试、checkpoint 检查、最小端到端 forward 和交接记录全部完成。
