# SAM3 GMF 创新点代码修改规范

## 1. 文档用途

本文件是给 Codex 执行的单阶段代码修改规范。本阶段只实现 GMF，不实现 DLRA、G-MoE，也不重构 SAM3 的其他模块。

目标数据流必须保持为：

```text
RGB + DSM
   ↓
  GMF
   ↓
SAM3 Image Encoder
```

其中 RGB 是主输入，DSM 是额外的高程/深度模态。GMF 的职责是完成两种模态在进入 SAM3 Image Encoder 之前的融合，并输出后续 SAM3 可以接受的特征或图像张量。

## 2. 已确认的范围

### 必须实现

- 接受 RGB 和 DSM 两路输入。
- 在 SAM3 Image Encoder 之前插入 GMF。
- 保证 RGB 与 DSM 的空间尺寸、batch 维度和设备一致；必要时按仓库既有规范完成显式对齐。
- GMF 输出必须与 SAM3 实际的输入接口兼容。
- 保留 SAM3 Image Encoder 原有的 32 个 ViT Block、注意力类型、位置编码、归一化和下游调用关系。
- 为新增模块提供明确的 shape 检查和最小单元/集成测试。

### 本阶段禁止实现

- 禁止修改 Attention、统一 qkv 或 DLRA。DLRA 由后续独立阶段完成。
- 禁止添加 G-MoE、Router、Small/Medium/Large Experts、Variance 或 Frequency 分支。
- 禁止修改 SAM3 的 decoder、mask head、loss、数据集标注协议，除非为了把 RGB/DSM 传到 GMF 所必需，且必须在交接记录中说明。
- 禁止改变 32 个 ViT Block 的数量或 global/window attention 分配。
- 禁止因为输入通道不匹配而直接删除、重命名或破坏原有 SAM3 权重；需要使用兼容的输入适配方式，并记录未加载参数。
- 禁止凭空引入参考论文中没有在当前方案确认的 GMF 子结构、损失项或训练策略。

## 3. 开始修改前必须完成的代码核对

Codex 必须先阅读实际仓库代码，再决定插入点；不能按文件名或假设修改。至少核对以下内容：

1. SAM3 Image Encoder 的构造函数、`forward` 签名和调用链。
2. 真实的输入张量格式（通常需要确认是 `[B, 3, H, W]`、是否已经做归一化、是否要求特定分辨率）。
3. `PatchEmbed` 或等效输入投影层的实现、输入通道数、stride、padding、输出格式（`[B,C,H',W']` 或 token 格式）。
4. 数据加载和 batch 组装位置，确认 DSM 当前是否已经存在、字段名是什么、dtype 和数值范围是什么。
5. Image Encoder 是否被多个入口复用，以及 checkpoint 加载、冻结参数和 device/dtype 管理方式。

核对结果必须写入阶段交接记录，至少包含实际文件路径、类/函数名、输入输出 shape 和最终插入位置。若仓库中没有可用的 DSM 输入，Codex 不得伪造数据集字段；应停止在数据接口适配处并报告阻塞点。

## 4. GMF 实现契约

由于当前已确认的是“RGB+DSM→GMF→SAM3 Image Encoder”的结构，而不是某个未经本任务再次核实的具体公式，Codex 应把 GMF 实现为独立、可测试的模块，并严格遵守以下契约：

### 输入

- `rgb`: `[B, 3, H, W]`。
- `dsm`: `[B, 1, H, W]`，若仓库实际 DSM 通道数不同，必须以数据接口核对结果为准并在报告中说明。
- 两路输入必须具有相同 batch 和空间尺寸；不一致时显式报错，或调用仓库已有的、可追溯的对齐逻辑。

### 输出

- 输出应当是 SAM3 实际入口所需的格式。
- 如果 SAM3 的输入投影只接受 3 通道图像，GMF 必须在其前面完成融合并输出 3 通道张量，或增加一个明确的、兼容初始化的输入适配层；不得暗中修改 PatchEmbed 的语义。
- 如果 SAM3 已有特征级输入接口，则 GMF 可以输出该接口要求的 `[B,C,H',W']` 特征，但必须以实际代码为准。
- 输出 shape、dtype、device 和数值范围必须在测试中验证。

### 参数与初始化

- 使用项目现有的模块注册、初始化、配置和 checkpoint 机制。
- 新增参数必须有稳定的 state-dict 前缀。
- 加载旧 SAM3 checkpoint 时，必须明确哪些键保持兼容、哪些键是新增键；不能静默吞掉非预期的 missing/unexpected keys。
- 不要在本阶段冻结或解冻 DLRA/G-MoE 参数，因为这些模块尚未加入。

## 5. 推荐的实施步骤

1. 建立基线：在不改代码的情况下运行现有最小 forward 或现有测试，记录输入输出 shape 和 checkpoint 加载结果。
2. 完成第 3 节的接口核对并写入修改说明。
3. 新建或修改 GMF 模块，使其只负责 RGB/DSM 融合。
4. 在实际 SAM3 Image Encoder 调用链中插入 GMF。
5. 补充配置开关或构造参数，使 GMF 可显式启用；默认行为必须按本阶段目标可复现。
6. 运行验证并保存修改文件清单、测试命令和结果。

## 6. 阶段验证要求

至少通过以下检查：

- 形状检查：合法 RGB/DSM 输入可以完成一次 forward，GMF 输出满足 SAM3 入口契约。
- 错误输入检查：batch、空间尺寸、dtype 或通道数错误时给出清晰错误。
- 梯度检查：GMF 参数和其前后连接的必要参数可以反向传播；无意中的 `detach` 必须修复。
- 回归检查：未启用 DSM/GMF 的原有调用路径不应被静默破坏；如果仓库不支持单模态回退，必须明确报告。
- checkpoint 检查：旧 checkpoint 的加载行为和新增参数的初始化行为都有记录。
- 结构检查：确认 32 个 ViT Block 仍然存在且 attention 分配未改变。

## 7. 交接给下一阶段的内容

阶段完成后必须输出一份简短交接记录，包含：

- GMF 实际插入文件、类名、调用位置。
- RGB、DSM、GMF 输出和 Image Encoder 输入的实际 shape。
- 是否修改了数据 batch、配置、checkpoint 加载逻辑；每项列出文件路径。
- 运行过的测试命令及结果。
- 已知限制或未解决问题。

下一阶段 Codex 只能在这份交接记录和现有代码基础上添加 DLRA，不得重写或绕过 GMF。
